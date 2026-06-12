#!/usr/bin/env python3
"""Decode Ryobi Phone Works pulse audio frames from WAV captures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analyze_wav import read_wav


MATERIAL_GROUPS = {
    0: "softwood, pine, beech",
    1: "hardwood, oak, birch, spruce",
    2: "drywall, plaster, masonry, concrete",
}

MOISTURE_TABLE = np.array(
    [
        [0.0, 0.0, 0.0],
        [5.0, 6.3, 5.3],
        [5.5, 7.3, 10.5],
        [6.5, 8.2, 15.8],
        [8.3, 10.3, 21.1],
        [11.3, 12.4, 26.3],
        [13.8, 16.5, 31.6],
        [15.7, 18.7, 36.8],
        [16.2, 19.4, 42.1],
        [17.8, 21.0, 47.4],
        [19.2, 22.4, 52.6],
        [20.0, 23.0, 57.9],
        [22.0, 25.0, 63.2],
        [22.5, 25.5, 68.4],
        [23.0, 26.0, 73.7],
        [23.5, 27.0, 78.9],
        [24.0, 28.0, 84.2],
        [25.0, 30.0, 89.5],
        [26.0, 31.0, 94.7],
        [28.0, 33.0, 100.0],
    ],
    dtype=float,
)


def moisture_percent_for_raw(raw: int, material_group: int) -> tuple[float, int, bool]:
    """Match MoistureActivity's clamp and odd-value interpolation."""
    group = max(0, min(material_group, 2))
    clamped_raw = max(6, min(int(raw), 44))
    odd = clamped_raw % 2 == 1
    lookup_raw = clamped_raw + 1 if odd else clamped_raw
    table_index = (lookup_raw - 6) // 2
    percent = float(MOISTURE_TABLE[table_index, group])
    if odd:
        previous = float(MOISTURE_TABLE[table_index - 1, group])
        percent -= (percent - previous) / 2.0
    return percent, clamped_raw, odd


def ryobi_peak_indices(samples: np.ndarray) -> np.ndarray:
    """Port of com.ryobi.tti.p0.b.b(float[])."""
    length = len(samples)
    peaks = np.zeros(length, dtype=np.int64)
    if length < 3:
        return peaks[:0]

    z = False
    z2 = False
    i2 = 0
    last = length - 1
    while i2 < last:
        f0 = float(samples[i2])
        i2 += 1
        f1 = float(samples[i2])
        if f0 <= 0.0 and f1 >= 0.0:
            z2 = True
        if f0 >= 0.0 and f1 <= 0.0:
            z = True
        if f1 <= -0.15 and z:
            break
        if f1 >= 0.1 and z2:
            z2 = False
            break

    i4 = 0
    found = 0
    limit = length - 2
    while i4 < limit:
        f0 = float(samples[i4])
        i6 = i4 + 1
        f1 = float(samples[i6])
        f2 = float(samples[i4 + 2])
        if f0 <= 0.0 and f1 >= 0.0:
            z2 = True
        if f1 >= 0.1 and z2:
            if f1 - f0 >= 0.0 and f2 - f1 <= 0.0:
                peaks[found] = i4
                found += 1
                z2 = False
        i4 = i6

    return peaks[:found]


def decode_bits(samples: np.ndarray, sample_rate: int) -> tuple[str, float, list[float]]:
    """Port of com.ryobi.tti.p0.b.c(float[], int)."""
    bits = ["0"] * 40
    peaks = ryobi_peak_indices(samples)
    if len(peaks) < 2:
        return "".join(bits), 0.0, []

    intervals = np.diff(peaks).astype(float) / float(sample_rate)
    out_index = 0
    total = 0.0
    used_intervals: list[float] = []
    for dt in intervals:
        if 2.3e-5 < dt < 0.0041:
            bits[out_index] = "1" if dt < 5.95e-4 else "0"
            out_index += 1
            used_intervals.append(float(dt))
        total += float(dt)
        if out_index >= 40:
            break

    frequency = 0.0 if total == 0.0 or out_index == 0 else out_index / total
    return "".join(bits), float(frequency), used_intervals


def ryobi_frame_info(bits: str, material_group: int) -> dict[str, object]:
    frame = bits[:39] if len(bits) >= 39 else bits
    info: dict[str, object] = {
        "bits": bits,
        "length": len(bits),
        "prefix_1010": frame.startswith("1010"),
        "suffix_010": frame.endswith("010"),
    }
    if len(bits) < 39:
        return info

    info["frame_39"] = frame
    info["device_id_bits_4_11"] = frame[4:11]
    info["device_id"] = int(frame[4:11], 2)
    info["raw_bits_11_31"] = frame[11:31]
    info["raw_value_tenths"] = int(frame[11:31], 2)
    info["raw_reading"] = int(frame[11:31], 2) // 10
    info["checksum_bits_31_36"] = frame[31:36]
    info["checksum_value"] = int(frame[31:36], 2)
    raw = int(info["raw_reading"])
    info["valid_moisture_frame"] = (
        info["prefix_1010"]
        and info["suffix_010"]
        and info["device_id"] == 0
        and 6 <= raw <= 44
    )

    group = max(0, min(material_group, 2))
    info["material_group"] = group
    info["material_group_name"] = MATERIAL_GROUPS[group]
    percent, clamped_raw, interpolated = moisture_percent_for_raw(raw, group)
    info["clamped_raw_reading"] = clamped_raw
    info["interpolated"] = interpolated
    info["moisture_percent"] = round(percent, 3)
    return info


def best_windows(samples: np.ndarray, sample_rate: int, window_ms: float) -> list[dict[str, object]]:
    window = int(sample_rate * window_ms / 1000.0)
    if window <= 0 or len(samples) < window:
        return []

    step = max(1, window // 8)
    ranked: list[tuple[float, int, str, float, list[float]]] = []
    for start in range(0, len(samples) - window + 1, step):
        chunk = samples[start : start + window]
        bits, freq, intervals = decode_bits(chunk, sample_rate)
        # Prefer frames with a Ryobi-looking preamble/suffix and nonzero decoded frequency.
        score = (20.0 if bits.startswith("1010") else 0.0) + (10.0 if bits.endswith("010") else 0.0)
        score += min(freq / 1000.0, 10.0)
        score += len(intervals) / 10.0
        ranked.append((score, start, bits, freq, intervals))

    ranked.sort(reverse=True, key=lambda row: row[0])
    results = []
    seen = set()
    for score, start, bits, freq, intervals in ranked[:20]:
        if bits in seen:
            continue
        seen.add(bits)
        results.append(
            {
                "start_s": round(start / sample_rate, 4),
                "score": round(score, 3),
                "frequency": round(freq, 2),
                "bits": bits,
                "interval_count": len(intervals),
                "first_intervals_ms": [round(dt * 1000.0, 4) for dt in intervals[:12]],
            }
        )
        if len(results) >= 8:
            break
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--material-group", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--window-ms", type=float, default=90.0)
    args = parser.parse_args()

    sample_rate, samples = read_wav(args.wav)
    samples = samples.astype(float)
    bits, freq, intervals = decode_bits(samples, sample_rate)
    output = {
        "path": str(args.wav),
        "sample_rate_hz": sample_rate,
        "duration_s": round(len(samples) / sample_rate, 4),
        "whole_capture": {
            "frequency": round(freq, 2),
            "interval_count": len(intervals),
            **ryobi_frame_info(bits, args.material_group),
        },
        "best_windows": [
            {**candidate, **ryobi_frame_info(str(candidate["bits"]), args.material_group)}
            for candidate in best_windows(samples, sample_rate, args.window_ms)
        ],
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
