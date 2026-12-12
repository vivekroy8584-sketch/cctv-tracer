# Test Data

Synthetic multi-camera test dataset for `cctv-tracer`.

## Files

- `target.jpg` — Reference photo of the target person (red jacket with white stripe, blue pants).
- `cam1_gate.mp4` — **Gate Cam 1** (`22.5726, 88.3639`, start `2026-12-12T10:00:00`). Contains the target person followed by a dark-gray cart distractor (which should be rejected at the default `75%` threshold).
- `cam2_plaza.mp4` — **Plaza Cam 2** (`22.5735, 88.3649`, start `2026-12-12T10:00:25`). Target appears ~143 m away ~20 s later (~7 m/s, valid).
- `cam3_exit.mp4` — **Exit Cam 3** (`22.5744, 88.3660`, start `2026-12-12T10:00:50`). Target appears ~151 m away ~20 s later (~7.6 m/s, valid).
- `cam4_impossible_jump.mp4` — **Distant Cam 4** (`22.5920, 88.3820`, start `2026-12-12T10:00:26`). ~2.7 km away only ~1 s after Cam 1/Cam 2, so `GET /api/sightings` filters it out under the default `MAX_SPEED_MS=20` check.
- `cameras.json` — Ready-to-use camera configuration referencing the local file paths above.

## How to use

1. Start the app (`python app.py` and open `http://127.0.0.1:8000`).
2. Upload `target.jpg` as the **Reference photo**.
3. Either:
   - Add cameras manually in the UI by clicking the map and pasting each `.mp4` path + start time, **or**
   - Copy `test_data\cameras.json` to the project root (`cameras.json`) before starting `app.py` to preload all 4 cameras.
4. Click **Start tracing** (default `75%` match strictness). Expected trace: **Gate Cam 1 → Plaza Cam 2 → Exit Cam 3** (with Distant Cam 4 filtered out by travel speed).
