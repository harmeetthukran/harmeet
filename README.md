# Conical Scan in Gen-2 IR Missile Seekers

An animated explainer (`conical_scan_explained.mp4`, 720p / ~47s) of how a
**conical-scan (con-scan)** infrared seeker tracks a target.

## What the video walks through

1. **Optics** — a tilted, spinning mirror squints the detector's narrow
   *instantaneous field of view* (IFOV) off the boresight and whirls it
   around, sweeping out a **cone** of look directions.
2. **The cone, end-on** — from the front, the IFOV simply orbits the
   tracking axis; one lap = one scan revolution.
3. **On axis (the null)** — when the target sits on the boresight, the IFOV
   stays equidistant from it all lap, so the detector output is **flat**.
   No modulation means perfectly centred.
4. **Off axis** — the IFOV sweeps near the target, then far, so the signal
   becomes **amplitude-modulated** at the scan frequency.
   *Modulation depth* → magnitude of the angular error; *phase of the peak*
   → direction of the error.
5. **Closing the loop** — the electronics compare the AM envelope against
   the scan's phase reference to produce pitch & yaw commands that swing the
   gimbal until the error → 0.
6. **Why Gen-2** — con-scan keeps the null on the tracked target, so a flare
   that breaks away sits off-axis and modulates, making it easier to
   discriminate and reject than with Gen-1 spin-scan.

## Regenerate

```bash
pip install matplotlib numpy pillow imageio imageio-ffmpeg
python3 generate_conscan.py
```

The detector is modelled as a Gaussian response in the angular distance
between the IFOV centre and the target, `s(t) = exp(-d(t)²/2σ²)`, which
reproduces the flat-on-axis / AM-off-axis behaviour the animation explains.

> Educational illustration of a tracking principle — geometry and signals
> are schematic, not to scale, and not specific to any fielded weapon.
