# CCTV Tracer

Multi-camera person and object tracing on an interactive OpenStreetMap UI. Upload a reference photo, place cameras on a map (using recorded video clips or live streams), and reconstruct the subject's movement path across cameras over time.

## Features

- **Reference Image Matching**: Encodes a reference photo and detected crops into L2-normalized embeddings using a pretrained `ResNet-18` (`IMAGENET1K_V1`) backbone and ranks matches by cosine similarity.
- **Detection & Tracking**:
  - **Motion detector** (`DETECTOR=motion`, default): OpenCV `MOG2` background subtraction + morphological filtering.
  - **People detector** (`DETECTOR=hog`): OpenCV `HOGDescriptor` default people detector.
  - **IoU Tracker**: Tracks moving objects across frames per camera (`IoU >= 0.3`) and saves the best-matching crop snapshot to `static/snaps/`.
- **No Persistent Video `/uploads`**: Recorded videos chosen in the UI are written to an OS temporary directory (`tempfile.mkdtemp`) and deleted automatically when a camera is removed or the server exits. Local paths can also be supplied via `cameras.json` or the `path` form field.
- **Flexible Camera Placement**: Place cameras either by clicking the map or entering **Latitude** / **Longitude** manually.
- **Street-Aware Path Tracing**: Routes consecutive camera sightings along OpenStreetMap streets (`Walking (streets)` or `Driving (roads)` via OSM/OSRM routing, or `Straight line`) and displays guessed street names and distances, falling back to a straight line if offline.
- **Travel-Speed Filtering & Replay**: Orders sightings chronologically, rejects physically impossible camera-to-camera jumps above `MAX_SPEED_MS` (default `20 m/s`), and provides a **Replay** slider.

## Setup & Run

1. **Create/activate a virtual environment** and install dependencies:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```
2. **Start the server**:
   ```bash
   python app.py
   ```
3. Open **http://127.0.0.1:8000** in your browser.

## Usage

1. **Reference photo**: Click **Choose photo** and upload a close crop of the target person or object.
2. **Add cameras**:
   - Enter a **Camera name** (auto-filled from filename if left blank for video files).
   - Choose **Recorded video** (click **Choose video** and set **Clip start time** so timelines align across cameras) or **Live stream** (`rtsp://...`, `http://...`, `rtmp://...`, or `0` for webcam).
   - Click the map or type **Latitude** and **Longitude**, then click **Add camera**.
3. **Trace**:
   - Adjust **Match strictness** (`50%`–`95%`, default `75%`) and **Path** mode (`Walking (streets)`, `Driving (roads)`, or `Straight line`).
   - Click **Start tracing** and use the **Replay** slider to step through sightings.

## Configuration (Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `STRIDE` | `5` | Process every `N`th frame per camera. |
| `MAX_SPEED_MS` | `20` | Maximum allowed travel speed (m/s) between cameras. |
| `DETECTOR` | `motion` | Detector mode: `motion` (any moving object) or `hog` (people only). |

## Optional Camera Preset & Test Data

- If `cameras.json` exists in the project root on startup, cameras are preloaded from it automatically.
- Sample synthetic clips, a reference image, and a ready-to-use preset are provided in [test_data/](file:///E:/cctv-tracer/cctv-tracer/test_data/README.md).

## Project Structure

```text
cctv-tracer/
├── app.py              # FastAPI backend, detection/tracking workers, routing & API
├── requirements.txt    # Python dependencies
├── static/
│   ├── index.html      # Leaflet map + control sidebar UI
│   └── snaps/          # Best-matching crop snapshots saved during tracing
└── test_data/          # Sample multi-camera test clips, target.jpg, and cameras.json
```

## API Endpoints

- `GET /` — Serves the web UI (`static/index.html`).
- `GET /api/cameras` — Lists configured cameras.
- `POST /api/cameras` — Adds a camera (`name`, `lat`, `lng`, `file` or `path`/`url`, optional `start_time`).
- `DELETE /api/cameras/{cid}` — Removes a camera and deletes its temporary video file if any.
- `POST /api/target` — Uploads and embeds the reference photo.
- `POST /api/start?thr=0.75` — Starts tracing workers across all added cameras.
- `POST /api/stop` — Stops active tracing workers.
- `GET /api/sightings` — Returns time-ordered, speed-filtered sightings.
- `GET /api/route?lat1=...&lng1=...&lat2=...&lng2=...&mode=foot` — Returns street-routed polyline points, street names, and distance.
