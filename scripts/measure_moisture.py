#!/usr/bin/env python3
"""Capture and decode a Ryobi ES3000 / Phone Works moisture reading."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from analyze_wav import read_wav
from decode_ryobi_audio import MATERIAL_GROUPS, best_windows, decode_bits, ryobi_frame_info


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAPTURE_DIR = ROOT / "captures"
GENERATED_DIR = ROOT / ".generated"
GENERATED_TONE = GENERATED_DIR / "read_tone_2200hz_square.wav"
REQUEST_BURST_STARTS_S = [
    1.153424,
    2.368866,
    3.550295,
    4.704195,
    5.919637,
    7.101066,
    8.254966,
    9.470408,
    10.651837,
]


def set_output_volume_max() -> None:
    subprocess.run(
        ["osascript", "-e", "set volume output volume 100 without output muted"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def write_read_tone(path: Path, frequency_hz: float, duration_s: float, sample_rate: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_count = int(sample_rate * duration_s)
    frames = np.arange(sample_count, dtype=np.float64)
    phase = (frames * frequency_hz / sample_rate) % 1.0
    left = np.where(phase < 0.5, 32767, -32768).astype("<i2")
    right_float = np.zeros(sample_count, dtype=np.float64)
    burst_samples = int(round(sample_rate * 0.003))
    burst_phase_offset = -0.114
    for start_s in REQUEST_BURST_STARTS_S:
        start = int(round(start_s * sample_rate))
        end = min(sample_count, start + burst_samples)
        if start >= sample_count or end <= start:
            continue
        burst_frames = np.arange(end - start, dtype=np.float64)
        burst_phase = (2.0 * np.pi * frequency_hz * burst_frames / sample_rate) + burst_phase_offset
        right_float[start:end] = np.sin(burst_phase)
    right = np.clip(np.round(right_float * 32767.0), -32768, 32767).astype("<i2")
    stereo = np.column_stack((left, right)).reshape(-1)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(stereo.tobytes())
    return path


def resolve_tone(args: argparse.Namespace) -> Path:
    if args.tone is not None:
        tone = args.tone.resolve()
        if not tone.exists():
            raise FileNotFoundError(f"read tone not found: {tone}")
        return tone
    return write_read_tone(GENERATED_TONE, args.tone_frequency, args.tone_duration)


def default_output_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return DEFAULT_CAPTURE_DIR / f"measure_{stamp}.wav"


def output_path_for(args: argparse.Namespace, index: int) -> Path:
    if args.output is None:
        return default_output_path()
    output = args.output
    if args.repeat <= 1:
        return output
    return output.with_name(f"{output.stem}_{index + 1:02d}{output.suffix}")


def capture_reading(args: argparse.Namespace, output: Path) -> Path:
    tone = resolve_tone(args)

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_volume_max:
        set_output_volume_max()

    ffmpeg_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "avfoundation",
        "-i",
        args.input_device,
        "-t",
        str(args.duration),
        "-ar",
        "44100",
        "-ac",
        "1",
        str(output),
    ]

    recorder = subprocess.Popen(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    player: subprocess.Popen[str] | None = None
    try:
        time.sleep(args.pre_roll)
        player = subprocess.Popen(
            ["afplay", str(tone)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        _, recorder_stderr = recorder.communicate()
        if recorder.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{recorder_stderr.strip()}")
    finally:
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                player.kill()
        if recorder.poll() is None:
            recorder.terminate()

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"capture did not create audio: {output}")
    return output


def decode_capture(path: Path, material_group: int, window_ms: float) -> dict[str, object]:
    sample_rate, samples = read_wav(path)
    samples = samples.astype(float)
    bits, frequency, intervals = decode_bits(samples, sample_rate)
    whole = {
        "source": "whole_capture",
        "frequency": round(frequency, 2),
        "interval_count": len(intervals),
        **ryobi_frame_info(bits, material_group),
    }
    windows = [
        {
            "source": "window",
            **candidate,
            **ryobi_frame_info(str(candidate["bits"]), material_group),
        }
        for candidate in best_windows(samples, sample_rate, window_ms)
    ]
    candidates = [whole, *windows]
    valid = [item for item in candidates if item.get("valid_moisture_frame")]
    summary: dict[str, object] = {
        "path": str(path),
        "sample_rate_hz": sample_rate,
        "duration_s": round(len(samples) / sample_rate, 4),
        "material_group": material_group,
        "material_group_name": MATERIAL_GROUPS[material_group],
        "whole_capture": whole,
        "best_windows": windows,
        "valid_frames": valid,
        "valid_frame_count": len(valid),
    }
    if valid:
        raw_values = [int(item["raw_reading"]) for item in valid]
        moisture_values = [float(item["moisture_percent"]) for item in valid]
        summary["reading"] = {
            "raw_median": statistics.median(raw_values),
            "raw_values": raw_values,
            "moisture_percent_median": round(statistics.median(moisture_values), 2),
            "moisture_percent_values": moisture_values,
        }
    return summary


def aggregate_summaries(summaries: list[dict[str, object]]) -> dict[str, object]:
    readings = [summary["reading"] for summary in summaries if "reading" in summary]
    aggregate: dict[str, object] = {
        "sample_count": len(summaries),
        "valid_sample_count": len(readings),
        "paths": [summary["path"] for summary in summaries],
    }
    if not readings:
        return aggregate

    raw_values = [float(reading["raw_median"]) for reading in readings]
    moisture_values = [float(reading["moisture_percent_median"]) for reading in readings]
    aggregate["raw_median"] = statistics.median(raw_values)
    aggregate["raw_range"] = [min(raw_values), max(raw_values)]
    aggregate["moisture_percent_median"] = round(statistics.median(moisture_values), 2)
    aggregate["moisture_percent_range"] = [round(min(moisture_values), 2), round(max(moisture_values), 2)]
    return aggregate


def append_log(path: Path, args: argparse.Namespace, aggregate: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = [
        "timestamp",
        "label",
        "reference_percent",
        "material_group",
        "material_group_name",
        "sample_count",
        "valid_sample_count",
        "raw_median",
        "raw_min",
        "raw_max",
        "moisture_percent_median",
        "moisture_percent_min",
        "moisture_percent_max",
        "paths",
    ]
    raw_range = aggregate.get("raw_range", ["", ""])
    moisture_range = aggregate.get("moisture_percent_range", ["", ""])
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "label": args.label or "",
        "reference_percent": "" if args.reference_percent is None else args.reference_percent,
        "material_group": args.material_group,
        "material_group_name": MATERIAL_GROUPS[args.material_group],
        "sample_count": aggregate["sample_count"],
        "valid_sample_count": aggregate["valid_sample_count"],
        "raw_median": aggregate.get("raw_median", ""),
        "raw_min": raw_range[0],
        "raw_max": raw_range[1],
        "moisture_percent_median": aggregate.get("moisture_percent_median", ""),
        "moisture_percent_min": moisture_range[0],
        "moisture_percent_max": moisture_range[1],
        "paths": ";".join(str(path) for path in aggregate["paths"]),
    }
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def print_human(summary: dict[str, object], label: str | None = None) -> None:
    if label:
        print(label)
    print(f"Capture: {summary['path']}")
    print(f"Material group {summary['material_group']}: {summary['material_group_name']}")
    reading = summary.get("reading")
    if not reading:
        print("No valid moisture frame decoded.")
        best = summary.get("best_windows", [])[:3]
        if best:
            print("Closest frames:")
            for item in best:
                print(
                    f"  bits={item.get('frame_39', item.get('bits'))} "
                    f"device={item.get('device_id')} raw={item.get('raw_reading')} "
                    f"valid={item.get('valid_moisture_frame')}"
                )
        return

    print(
        "Reading: "
        f"{reading['moisture_percent_median']:.1f}% "
        f"(raw median {reading['raw_median']}, raw frames {reading['raw_values']}, "
        f"valid frames {summary['valid_frame_count']})"
    )


def print_aggregate(aggregate: dict[str, object]) -> None:
    if aggregate["sample_count"] <= 1:
        return
    print("")
    if aggregate["valid_sample_count"] == 0:
        print(f"Aggregate: no valid readings across {aggregate['sample_count']} samples.")
        return
    print(
        "Aggregate: "
        f"{aggregate['moisture_percent_median']:.1f}% median "
        f"(range {aggregate['moisture_percent_range'][0]:.1f}.."
        f"{aggregate['moisture_percent_range'][1]:.1f}%), "
        f"raw median {aggregate['raw_median']} "
        f"(range {aggregate['raw_range'][0]}..{aggregate['raw_range'][1]}), "
        f"{aggregate['valid_sample_count']}/{aggregate['sample_count']} valid samples"
    )


def list_devices() -> int:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    print(proc.stderr.strip())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-device", default=":1", help='ffmpeg AVFoundation input, e.g. ":1"')
    parser.add_argument("--tone", type=Path, help="optional WAV tone to play instead of synthesizing one")
    parser.add_argument("--tone-frequency", type=float, default=2200.0)
    parser.add_argument("--tone-duration", type=float, default=10.8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--duration", type=float, default=7.0)
    parser.add_argument("--pre-roll", type=float, default=0.4)
    parser.add_argument("--repeat", type=int, default=1, help="number of measurements to capture")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between repeated captures")
    parser.add_argument("--material-group", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--window-ms", type=float, default=90.0)
    parser.add_argument("--decode-only", type=Path, help="decode an existing WAV instead of recording")
    parser.add_argument("--json", action="store_true", help="print full JSON decode")
    parser.add_argument("--label", help="sample label to include in calibration logs")
    parser.add_argument("--reference-percent", type=float, help="reference meter value to include in logs")
    parser.add_argument("--log", type=Path, help="append aggregate reading to a CSV calibration log")
    parser.add_argument("--list-devices", action="store_true", help="list AVFoundation devices")
    parser.add_argument("--no-volume-max", action="store_true")
    args = parser.parse_args()

    try:
        if args.list_devices:
            return list_devices()
        if args.repeat < 1:
            raise ValueError("--repeat must be at least 1")
        if args.decode_only and args.repeat != 1:
            raise ValueError("--repeat cannot be used with --decode-only")
        if args.decode_only:
            summaries = [decode_capture(args.decode_only.resolve(), args.material_group, args.window_ms)]
        else:
            summaries = []
            for index in range(args.repeat):
                if index > 0:
                    time.sleep(args.interval)
                path = capture_reading(args, output_path_for(args, index))
                summaries.append(decode_capture(path, args.material_group, args.window_ms))
        aggregate = aggregate_summaries(summaries)
        if args.log:
            append_log(args.log, args, aggregate)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"samples": summaries, "aggregate": aggregate}, indent=2))
    else:
        for index, summary in enumerate(summaries):
            label = f"Sample {index + 1}/{len(summaries)}:" if len(summaries) > 1 else None
            print_human(summary, label=label)
            if index + 1 < len(summaries):
                print("")
        print_aggregate(aggregate)
        if args.log:
            print(f"Logged aggregate to {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
