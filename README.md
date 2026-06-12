# Ryobi ES3000 Moisture Meter Revival

This workspace decodes a Ryobi ES3000 / Phone Works moisture meter through a
Mac audio port.

## Quick Use

Requirements:

- macOS with the ES3000 connected through an audio input/output adapter
- `ffmpeg` for AVFoundation recording
- Python 3 with `numpy`

Plug the ES3000 into the audio jack, keep macOS output routed to the external
headphones, then press the pins into the material and run:

```sh
python3 scripts/measure_moisture.py --material-group 1
```

For a more stable reading, capture a short series and use the aggregate:

```sh
python3 scripts/measure_moisture.py --material-group 1 --repeat 3
```

Material groups match the original app:

- `0`: softwood, pine, beech
- `1`: hardwood, oak, birch, spruce
- `2`: drywall, plaster, masonry, concrete

To decode an existing capture:

```sh
python3 scripts/measure_moisture.py --decode-only captures/bridged_app_x1100.wav --material-group 1
```

When comparing against another meter, log paired calibration points:

```sh
python3 scripts/measure_moisture.py --repeat 3 --label "pine board spot 1" --reference-percent 12.4 --log calibration.csv
```

If the input device index changes:

```sh
python3 scripts/measure_moisture.py --list-devices
python3 scripts/measure_moisture.py --input-device :1
```

By default the script synthesizes the read tone: a 2.2 kHz square wave on the
left audio channel plus short right-channel request bursts. You can also pass a
captured or extracted WAV with `--tone path/to/read-tone.wav`.

## What Was Reversed

No public ES3000 protocol reverse-engineering notes turned up. The archived
Android app and manual were enough to reconstruct the read path.

The original app plays a loud 2.2 kHz left-channel square wave with brief
right-channel request bursts, then records the microphone channel. The ES3000
modulates a pulse train back into the mic input. A frame is treated as 39 useful
bits:

- Prefix: `1010`
- Device id: bits `4..10`; moisture meter reads use device id `0`
- Raw moisture payload: bits `11..30`, parsed as an integer and divided by `10`
- App-visible frame suffix: `010`

The original app clamps raw readings to `6..44`. Odd raw readings are rounded up
to the next even table row and interpolated halfway back to the previous row.

## Sample Captures

The `captures/` directory includes curated WAV captures used while validating
the decoder:

- `air_app_x1100.wav`
- `wood_confirmed_app_x1100.wav`
- `damp_cloth_app_tone.wav`
- `damp_cloth_generated_tone.wav`
- `bridged_app_x1100.wav` (wet finger contact)

Ad-hoc `measure_*.wav` captures are ignored by git.
