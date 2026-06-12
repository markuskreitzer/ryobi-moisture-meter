# ES3000 Reverse-Engineering Notes

Sources checked:

- Official manual PDF from Home Depot:
  `https://images.thdstatic.com/catalog/pdfImages/ca/caa495a0-055a-4830-8787-8734351edf65.pdf`
- Archived Android app pages from APKPure and APKCombo.
- Decompiled `com.ryobitools.phoneworks` APK, version 2.21.

Findings:

- The manual says to plug the device into the headphone jack, turn the phone
  volume up, select a material, insert the pins, and wait for the reading to
  stabilize.
- `g0.java` plays `R.raw.x_1100ms_audiofile` for moisture readings.
- `p0/b.java` decodes pulse timing into bits.
- `utils/d.java` parses device id bits `4..10` and raw payload bits `11..30`.
- `MoistureActivity.java` maps raw readings to displayed percent with the
  table now embedded in `scripts/decode_ryobi_audio.py`.
- The read tone has a continuous 2.2 kHz square wave on the left channel and
  short right-channel 2.2 kHz sine request bursts. Reproducing both parts made
  the public-source synthesized tone decode successfully.

Observed captures:

- Air decoded as raw `6`, displayed `0.0%`.
- The tested dry wood also decoded as raw `6`, likely below the app's display
  floor or not making enough conductive contact.
- A wet finger decoded as raw `26..27`; for default hardwood group `1`, that is
  about `22.4..22.7%`. This confirms the device path is alive and probe contact
  changes the returned measurement.
- A damp cloth decoded as raw `19` with the synthesized tone path, about
  `17.6%` for default hardwood group `1`.
