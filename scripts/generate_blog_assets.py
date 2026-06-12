#!/usr/bin/env python3
"""Generate SVG figures for the Ryobi ES3000 blog post."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np

from analyze_wav import read_wav
from decode_ryobi_audio import decode_bits, moisture_percent_for_raw, ryobi_peak_indices
from measure_moisture import decode_capture, write_read_tone


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (
    ROOT.parent
    / "front_end"
    / "kreitzer-dot-dev"
    / "public"
    / "blog"
    / "ryobi-es3000-audio-revival"
)
SYNTH_TONE = ROOT / ".generated" / "read_tone_2200hz_square.wav"


COLORS = {
    "bg": "#08111f",
    "panel": "#0f172a",
    "grid": "#263247",
    "text": "#e5eefc",
    "muted": "#94a3b8",
    "orange": "#f97316",
    "cyan": "#22d3ee",
    "green": "#34d399",
    "red": "#fb7185",
    "yellow": "#facc15",
    "purple": "#a78bfa",
    "blue": "#60a5fa",
}


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def start_svg(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        "<style>",
        "text{font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}",
        ".title{font-size:22px;font-weight:700;fill:#e5eefc}",
        ".subtitle{font-size:13px;fill:#94a3b8}",
        ".axis{font-size:12px;fill:#94a3b8}",
        ".tick{font-size:11px;fill:#94a3b8}",
        ".mono{font-family:'SFMono-Regular',ui-monospace,Menlo,monospace}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="{COLORS["bg"]}"/>',
        f'<text x="32" y="34" class="title">{esc(title)}</text>',
    ]


def finish_svg(parts: list[str], path: Path) -> None:
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n")


def polyline(points: list[tuple[float, float]], color: str, width: float = 2.0, opacity: float = 1.0) -> str:
    data = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}" points="{data}"/>'


def plot_area(parts: list[str], left: int, top: int, width: int, height: int, x_ticks: int = 6, y_ticks: int = 5) -> None:
    parts.append(f'<rect x="{left}" y="{top}" width="{width}" height="{height}" rx="10" fill="{COLORS["panel"]}" stroke="{COLORS["grid"]}"/>')
    for i in range(1, x_ticks):
        x = left + width * i / x_ticks
        parts.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + height}" stroke="{COLORS["grid"]}" stroke-width="1"/>')
    for i in range(1, y_ticks):
        y = top + height * i / y_ticks
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + width}" y2="{y:.2f}" stroke="{COLORS["grid"]}" stroke-width="1"/>')


def make_mapper(left: int, top: int, width: int, height: int, x_min: float, x_max: float, y_min: float, y_max: float):
    def map_point(x: float, y: float) -> tuple[float, float]:
        px = left + (x - x_min) / (x_max - x_min) * width
        py = top + height - (y - y_min) / (y_max - y_min) * height
        return px, py

    return map_point


def send_request_waveform(out: Path) -> None:
    write_read_tone(SYNTH_TONE, 2200.0, 10.8)
    sr, data = read_wav(SYNTH_TONE)
    import wave

    with wave.open(str(SYNTH_TONE), "rb") as wav:
        raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float) / 32768.0
        stereo = raw.reshape(-1, 2)

    start = int(1.150 * sr)
    stop = int(1.162 * sr)
    t_ms = (np.arange(start, stop) / sr - start / sr) * 1000.0
    left = stereo[start:stop, 0]
    right = stereo[start:stop, 1]
    width, height = 1100, 520
    parts = start_svg(width, height, "The Audio Request: 2.2 kHz Drive + Request Burst")
    parts.append('<text x="32" y="58" class="subtitle">Synthesized from the reversed app waveform: left channel drives the sensor, right channel gates short requests.</text>')
    left_box = (70, 95, 980, 150)
    right_box = (70, 300, 980, 150)
    for title, y, color, box in [
        ("Left channel: continuous square-wave excitation", left, COLORS["orange"], left_box),
        ("Right channel: 3 ms sine request burst", right, COLORS["cyan"], right_box),
    ]:
        x0, y0, w, h = box
        plot_area(parts, x0, y0, w, h)
        mapper = make_mapper(x0, y0, w, h, float(t_ms[0]), float(t_ms[-1]), -1.1, 1.1)
        pts = [mapper(float(t_ms[i]), float(y[i])) for i in range(0, len(t_ms), 2)]
        parts.append(polyline(pts, color, 2.0))
        parts.append(f'<text x="{x0}" y="{y0 - 12}" class="axis">{esc(title)}</text>')
        parts.append(f'<text x="{x0 + w - 70}" y="{y0 + h + 28}" class="axis">time (ms)</text>')
        for label, val in [("-1", -1), ("0", 0), ("1", 1)]:
            _, py = mapper(float(t_ms[0]), val)
            parts.append(f'<text x="{x0 - 34}" y="{py + 4:.2f}" class="tick">{label}</text>')
    finish_svg(parts, out / "send-request-waveform.svg")


def find_valid_window(path: Path, material_group: int = 1, window_ms: float = 90.0) -> tuple[int, int, str]:
    from decode_ryobi_audio import best_windows, ryobi_frame_info

    sr, samples = read_wav(path)
    windows = best_windows(samples.astype(float), sr, window_ms)
    for candidate in windows:
        info = ryobi_frame_info(str(candidate["bits"]), material_group)
        if info.get("valid_moisture_frame"):
            start = int(float(candidate["start_s"]) * sr)
            return sr, start, str(candidate["bits"])
    bits, _, _ = decode_bits(samples.astype(float), sr)
    return sr, 0, bits


def receive_frame_waveform(out: Path, capture: Path) -> None:
    sr, start, bits = find_valid_window(capture)
    _, samples = read_wav(capture)
    samples = samples.astype(float)
    stop = min(len(samples), start + int(sr * 0.09))
    chunk = samples[start:stop]
    peaks = ryobi_peak_indices(chunk)
    t_ms = np.arange(len(chunk)) / sr * 1000.0
    width, height = 1100, 520
    parts = start_svg(width, height, "Returned Sensor Frame on the Microphone Channel")
    parts.append(f'<text x="32" y="58" class="subtitle">Damp cloth capture, first valid frame. Decoded prefix: <tspan class="mono">{esc(bits[:12])}</tspan></text>')
    box = (72, 90, 980, 330)
    plot_area(parts, *box)
    x0, y0, w, h = box
    y_max = max(0.12, float(np.max(np.abs(chunk))) * 1.15)
    mapper = make_mapper(x0, y0, w, h, float(t_ms[0]), float(t_ms[-1]), -y_max, y_max)
    step = max(1, len(chunk) // 1400)
    pts = [mapper(float(t_ms[i]), float(chunk[i])) for i in range(0, len(chunk), step)]
    parts.append(polyline(pts, COLORS["green"], 1.6))
    for peak in peaks[:40]:
        px, _ = mapper(float(t_ms[int(peak)]), 0.0)
        parts.append(f'<line x1="{px:.2f}" y1="{y0}" x2="{px:.2f}" y2="{y0 + h}" stroke="{COLORS["yellow"]}" stroke-width="0.8" opacity="0.35"/>')
    parts.append(f'<text x="{x0}" y="{y0 + h + 30}" class="axis">90 ms receive window; yellow markers are detected positive peaks.</text>')
    finish_svg(parts, out / "receive-frame-waveform.svg")


def decoded_bit_timing(out: Path, capture: Path) -> None:
    sr, start, bits = find_valid_window(capture)
    _, samples = read_wav(capture)
    chunk = samples[start : start + int(sr * 0.09)].astype(float)
    peaks = ryobi_peak_indices(chunk)
    intervals_ms = np.diff(peaks).astype(float) / sr * 1000.0
    used = [dt for dt in intervals_ms if 0.023 < dt < 4.1][:39]
    decoded = ["1" if dt < 0.595 else "0" for dt in used]
    width, height = 1100, 520
    parts = start_svg(width, height, "Bit Timing Turns Audio Pulses into a Moisture Frame")
    parts.append('<text x="32" y="58" class="subtitle">Short intervals decode as 1, longer intervals decode as 0. Threshold: 0.595 ms.</text>')
    box = (70, 95, 980, 300)
    plot_area(parts, *box, x_ticks=8, y_ticks=5)
    x0, y0, w, h = box
    y_max = max(1.2, max(used) * 1.15 if used else 1.2)
    bar_w = w / max(len(used), 1) * 0.72
    for i, dt in enumerate(used):
        x = x0 + w * i / max(len(used), 1)
        bar_h = dt / y_max * h
        color = COLORS["cyan"] if decoded[i] == "1" else COLORS["purple"]
        parts.append(f'<rect x="{x:.2f}" y="{y0 + h - bar_h:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="{color}" opacity="0.9"/>')
    threshold_y = y0 + h - (0.595 / y_max * h)
    parts.append(f'<line x1="{x0}" y1="{threshold_y:.2f}" x2="{x0 + w}" y2="{threshold_y:.2f}" stroke="{COLORS["red"]}" stroke-width="2" stroke-dasharray="6 6"/>')
    parts.append(f'<text x="{x0 + 10}" y="{threshold_y - 8:.2f}" class="axis">0.595 ms threshold</text>')
    parts.append(f'<text x="{x0}" y="{y0 + h + 32}" class="axis mono">decoded: {esc("".join(decoded[:39]))}</text>')
    finish_svg(parts, out / "decoded-bit-timing.svg")


def moisture_readings(out: Path) -> None:
    captures = [
        ("Air", ROOT / "captures" / "air_app_x1100.wav"),
        ("Dry wood", ROOT / "captures" / "wood_confirmed_app_x1100.wav"),
        ("Damp cloth\\napp tone", ROOT / "captures" / "damp_cloth_app_tone.wav"),
        ("Damp cloth\\nsynth tone", ROOT / "captures" / "damp_cloth_generated_tone.wav"),
        ("Wet finger", ROOT / "captures" / "bridged_app_x1100.wav"),
    ]
    rows = []
    for label, path in captures:
        summary = decode_capture(path, 1, 90.0)
        reading = summary.get("reading", {})
        rows.append(
            {
                "label": label,
                "raw": float(reading.get("raw_median", 0)),
                "moisture": float(reading.get("moisture_percent_median", 0)),
            }
        )

    width, height = 1100, 560
    parts = start_svg(width, height, "Actual Captures: Probe Contact Changes the Decoded Reading")
    parts.append('<text x="32" y="58" class="subtitle">Mapped with the original app table for material group 1: hardwood, oak, birch, spruce.</text>')
    box = (85, 105, 930, 330)
    plot_area(parts, *box, x_ticks=5, y_ticks=5)
    x0, y0, w, h = box
    y_max = 30.0
    bar_gap = 36
    bar_w = (w - bar_gap * (len(rows) + 1)) / len(rows)
    for i, row in enumerate(rows):
        x = x0 + bar_gap + i * (bar_w + bar_gap)
        bar_h = row["moisture"] / y_max * h
        color = [COLORS["muted"], COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]][i]
        label_lines = str(row["label"]).replace("\\n", "\n").splitlines()
        parts.append(f'<rect x="{x:.2f}" y="{y0 + h - bar_h:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" rx="7" fill="{color}"/>')
        parts.append(f'<text x="{x + bar_w / 2:.2f}" y="{y0 + h - bar_h - 10:.2f}" text-anchor="middle" class="axis">{row["moisture"]:.1f}%</text>')
        parts.append(f'<text x="{x + bar_w / 2:.2f}" y="{y0 + h + 28:.2f}" text-anchor="middle" class="tick">{esc(label_lines[0])}</text>')
        if len(label_lines) > 1:
            parts.append(f'<text x="{x + bar_w / 2:.2f}" y="{y0 + h + 44:.2f}" text-anchor="middle" class="tick">{esc(label_lines[1])}</text>')
        parts.append(f'<text x="{x + bar_w / 2:.2f}" y="{y0 + h + 68:.2f}" text-anchor="middle" class="tick mono">raw {row["raw"]:g}</text>')
    for value in [0, 10, 20, 30]:
        y = y0 + h - value / y_max * h
        parts.append(f'<text x="{x0 - 48}" y="{y + 4:.2f}" class="tick">{value}%</text>')
    finish_svg(parts, out / "moisture-readings.svg")


def material_curves(out: Path) -> None:
    raw_values = list(range(6, 45))
    groups = [
        (0, "softwood / pine / beech", COLORS["cyan"]),
        (1, "hardwood / oak / birch / spruce", COLORS["orange"]),
        (2, "drywall / plaster / masonry / concrete", COLORS["green"]),
    ]
    width, height = 1100, 560
    parts = start_svg(width, height, "The Original App's Raw-to-Percent Mapping")
    parts.append('<text x="32" y="58" class="subtitle">The decoder preserves the Ryobi table and odd-value interpolation before calibration.</text>')
    box = (80, 100, 850, 340)
    plot_area(parts, *box, x_ticks=8, y_ticks=5)
    x0, y0, w, h = box
    mapper = make_mapper(x0, y0, w, h, 6, 44, 0, 100)
    for group, label, color in groups:
        pts = []
        for raw in raw_values:
            percent, _, _ = moisture_percent_for_raw(raw, group)
            pts.append(mapper(raw, percent))
        parts.append(polyline(pts, color, 3.0))
        lx, ly = mapper(44, moisture_percent_for_raw(44, group)[0])
        parts.append(f'<circle cx="{lx:.2f}" cy="{ly:.2f}" r="4" fill="{color}"/>')
    legend_x = 955
    legend_y = 140
    for i, (_, label, color) in enumerate(groups):
        y = legend_y + i * 42
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 34}" y2="{y}" stroke="{color}" stroke-width="4"/>')
        parts.append(f'<text x="{legend_x + 44}" y="{y + 5}" class="axis">{esc(label)}</text>')
    parts.append(f'<text x="{x0 + w - 86}" y="{y0 + h + 34}" class="axis">raw reading</text>')
    parts.append(f'<text x="{x0 - 54}" y="{y0 + 10}" class="axis">100%</text>')
    parts.append(f'<text x="{x0 - 38}" y="{y0 + h + 4}" class="axis">0%</text>')
    finish_svg(parts, out / "material-curves.svg")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir
    send_request_waveform(out)
    receive_frame_waveform(out, ROOT / "captures" / "damp_cloth_generated_tone.wav")
    decoded_bit_timing(out, ROOT / "captures" / "damp_cloth_generated_tone.wav")
    moisture_readings(out)
    material_curves(out)
    print(f"wrote blog assets to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
