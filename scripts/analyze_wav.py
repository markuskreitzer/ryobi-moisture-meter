#!/usr/bin/env python3
"""Analyze short Ryobi ES3000 audio captures."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np


def read_wav(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    elif sample_width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sample_width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    return sample_rate, data


def strongest_peaks(sample_rate: int, data: np.ndarray, count: int = 12) -> list[dict[str, float]]:
    if data.size < 1024:
        return []

    centered = data - float(np.mean(data))
    window = np.hanning(centered.size)
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / sample_rate)
    mags = np.abs(spectrum)

    valid = (freqs >= 5.0) & (freqs <= min(22000.0, sample_rate / 2.0))
    freqs = freqs[valid]
    mags = mags[valid]
    if mags.size == 0:
        return []

    local_max = np.r_[False, (mags[1:-1] > mags[:-2]) & (mags[1:-1] >= mags[2:]), False]
    indices = np.flatnonzero(local_max)
    if indices.size == 0:
        indices = np.arange(mags.size)

    top = indices[np.argsort(mags[indices])[-count:]][::-1]
    max_mag = float(np.max(mags)) or 1.0
    return [
        {
            "hz": round(float(freqs[i]), 2),
            "relative_db": round(20.0 * math.log10((float(mags[i]) + 1e-18) / max_mag), 2),
        }
        for i in top
    ]


def zero_crossing_rate(sample_rate: int, data: np.ndarray) -> float:
    centered = data - float(np.mean(data))
    crossings = np.count_nonzero(np.diff(np.signbit(centered)))
    return crossings / max(data.size / sample_rate, 1e-9)


def analyze(path: Path) -> dict[str, object]:
    sample_rate, data = read_wav(path)
    if data.size == 0:
        raise ValueError(f"{path} has no audio samples")

    rms = float(np.sqrt(np.mean(np.square(data))))
    peak = float(np.max(np.abs(data)))
    dc = float(np.mean(data))
    return {
        "path": str(path),
        "sample_rate_hz": sample_rate,
        "duration_s": round(data.size / sample_rate, 4),
        "rms": round(rms, 8),
        "rms_dbfs": round(20.0 * math.log10(rms + 1e-18), 2),
        "peak": round(peak, 8),
        "peak_dbfs": round(20.0 * math.log10(peak + 1e-18), 2),
        "dc_offset": round(dc, 8),
        "zero_crossings_per_s": round(zero_crossing_rate(sample_rate, data), 2),
        "peaks": strongest_peaks(sample_rate, data),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()

    results = [analyze(path) for path in args.wav]
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
