"""Multi-camera object/person tracing on a map.
Per camera: OpenCV detector + IoU tracker -> crop embedding -> cosine match vs reference image.
Sightings are ordered in time and filtered by a max-travel-speed check."""
import atexit, json, math, os, shutil, tempfile, threading, time, urllib.request
from datetime import datetime, timedelta
import cv2, numpy as np, torch, torchvision
from torchvision import transforms as T
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE = os.path.dirname(os.path.abspath(__file__))
CF = os.path.join(BASE, "cameras.json")   # optional preset; cameras are normally added in the UI
CAMS = json.load(open(CF)) if os.path.exists(CF) else []
CAM = {c["id"]: c for c in CAMS}
TMP = tempfile.mkdtemp(prefix="cctv_tracer_")
atexit.register(shutil.rmtree, TMP, True)
SNAPS = os.path.join(BASE, "static", "snaps"); os.makedirs(SNAPS, exist_ok=True)
STRIDE = int(os.getenv("STRIDE", 5))        # process every Nth frame
MAXV = float(os.getenv("MAX_SPEED_MS", 20)) # reject impossible camera-to-camera jumps
DET = os.getenv("DETECTOR", "motion")       # "motion" = any moving object, "hog" = people only

net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = torch.nn.Identity(); net.eval()
tf = T.Compose([T.Resize((128, 128)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def embed(bgr):
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        return torch.nn.functional.normalize(net(tf(img)[None])[0], dim=0)

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0
    i = w * h
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

class Tracker:
    """Minimal IoU tracker: keeps a stable ID while a box keeps overlapping."""
    def __init__(self): self.t, self.next = {}, 1
    def update(self, boxes):
        out, used = [], set()
        for b in boxes:
            cand = [(iou(b, tb), tid) for tid, (tb, _) in self.t.items() if tid not in used]
            best, tid = max(cand, default=(0, None))
            if tid is None or best < 0.3: tid, self.next = self.next, self.next + 1
            used.add(tid); self.t[tid] = (b, 0); out.append((b, tid))
        for tid in [k for k in self.t if k not in used]:
            tb, age = self.t[tid]
            if age > 10: del self.t[tid]
            else: self.t[tid] = (tb, age + 1)
        return out

def make_detector():
    """Returns f(frame, run) -> boxes. Motion mode must see every frame to learn the background."""
    if DET == "hog":
        hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        def f(frame, run):
            if not run: return []
            rects, _ = hog.detectMultiScale(cv2.resize(frame, None, fx=.5, fy=.5), winStride=(8, 8), scale=1.05)
            return [(x*2, y*2, (x+w)*2, (y+h)*2) for x, y, w, h in rects]
        return f
    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)
    k = np.ones((5, 5), np.uint8)
    def f(frame, run):
        m = bg.apply(frame)
        if not run: return []
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), k, iterations=3)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        H, W = frame.shape[:2]
        return [(x, y, x+w, y+h) for x, y, w, h in map(cv2.boundingRect, cs) if w*h > 0.002*W*H]
    return f

S = {"target": None, "gen": 0, "thr": 0.75, "sightings": {}}
lock = threading.Lock()
ROUTES, route_lock = {}, threading.Lock()

def worker(cam, gen):
    detect, tracker = make_detector(), Tracker()  # own state per camera
    src = str(cam["source"])
    live = src.isdigit() or src.startswith(("rtsp", "http", "rtmp"))
    path = src if live and not src.isdigit() else (int(src) if src.isdigit() else os.path.join(BASE, src))
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    t0 = datetime.fromisoformat(cam.get("start_time", datetime.now().isoformat()))
    n = 0
    try:
        while S["gen"] == gen and cam["id"] in CAM:
            ok, frame = cap.read()
            if not ok:
                if not live: break              # recorded clip finished
                time.sleep(2); cap.release(); cap = cv2.VideoCapture(path); continue  # live: reconnect
            n += 1
            run = n % STRIDE == 0
            boxes = detect(frame, run)
            if not run: continue
            ts = datetime.now() if live else t0 + timedelta(seconds=n / fps)
            for (x1, y1, x2, y2), tid in tracker.update(boxes):
                crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                with lock: tgt, thr = S["target"], S["thr"]
                if tgt is None or crop.size == 0 or min(crop.shape[:2]) < 20: continue
                sim = float(embed(crop) @ tgt)
                if sim < thr: continue
                key = f'{cam["id"]}_{tid}'
                with lock:
                    s = S["sightings"].setdefault(key, {"id": key, "cam": cam["id"], "first": ts.isoformat(), "best": 0})
                    s["last"] = ts.isoformat()
                    if sim > s["best"]:
                        s["best"] = sim; cv2.imwrite(os.path.join(SNAPS, key + ".jpg"), crop)
                        s["snap"] = f"/static/snaps/{key}.jpg"
    finally:
        cap.release()
        if cam.get("temp") and cam["id"] not in CAM:
            try: os.remove(cam["temp"])
            except OSError: pass

def hav(a, b):
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b["lng"] - a["lng"]) / 2) ** 2
    return 12742000 * math.asin(math.sqrt(h))

def route_segment(lat1: float, lng1: float, lat2: float, lng2: float, mode: str = "foot"):
    dist_direct = round(hav({"lat": lat1, "lng": lng1}, {"lat": lat2, "lng": lng2}), 1)
    if mode == "straight" or (abs(lat1 - lat2) < 1e-6 and abs(lng1 - lng2) < 1e-6):
        return {"points": [[lat1, lng1], [lat2, lng2]], "distance": dist_direct, "streets": [], "routed": False}
    prof = "car" if mode == "car" else "foot"
    key = (round(lat1, 6), round(lng1, 6), round(lat2, 6), round(lng2, 6), prof)
    with route_lock:
        if key in ROUTES:
            return ROUTES[key]
    coords_q = f"{lng1},{lat1};{lng2},{lat2}?overview=full&geometries=geojson&steps=true"
    urls = [
        f"https://routing.openstreetmap.de/routed-{prof}/route/v1/driving/{coords_q}",
        f"https://router.project-osrm.org/route/v1/driving/{coords_q}",
    ]
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "cctv-tracer/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read())
            if not data.get("routes"):
                continue
            r0 = data["routes"][0]
            pts = [[pt[1], pt[0]] for pt in r0["geometry"]["coordinates"]]
            if not pts:
                continue
            if abs(pts[0][0] - lat1) > 1e-5 or abs(pts[0][1] - lng1) > 1e-5:
                pts.insert(0, [lat1, lng1])
            if abs(pts[-1][0] - lat2) > 1e-5 or abs(pts[-1][1] - lng2) > 1e-5:
                pts.append([lat2, lng2])
            streets = []
            for leg in r0.get("legs", []):
                for st in leg.get("steps", []):
                    nm = (st.get("name") or "").strip()
                    if nm and nm not in streets:
                        streets.append(nm)
            out = {"points": pts, "distance": round(r0.get("distance", dist_direct), 1), "streets": streets, "routed": True}
            with route_lock:
                ROUTES[key] = out
            return out
        except Exception:
            continue
    return {"points": [[lat1, lng1], [lat2, lng2]], "distance": dist_direct, "streets": [], "routed": False}

app = FastAPI()

@app.get("/")
def index(): return FileResponse(os.path.join(BASE, "static", "index.html"))

def kind(c):
    src = str(c["source"])
    return "Live stream" if src.isdigit() or src.startswith(("rtsp", "http", "rtmp")) else "Recorded video"

@app.get("/api/cameras")
def cameras(): return [{**{k: c[k] for k in ("id", "name", "lat", "lng")}, "kind": kind(c)} for c in CAMS]

@app.post("/api/cameras")
def add_camera(name: str = Form(...), lat: float = Form(...), lng: float = Form(...),
               url: str = Form(""), path: str = Form(""), start_time: str = Form(""),
               file: UploadFile = File(None)):
    cid = f"cam{int(time.time() * 1000)}"
    temp_path = None
    if file is not None and file.filename:
        ext = os.path.splitext(file.filename)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(dir=TMP, prefix=cid + "_", suffix=ext, delete=False) as tf:
            shutil.copyfileobj(file.file, tf)
            src = temp_path = tf.name
    else:
        src = (path or url).strip()
        if len(src) >= 2 and src[0] == src[-1] and src[0] in ('"', "'"):
            src = src[1:-1].strip()
        if src and not (src.isdigit() or src.startswith(("rtsp", "http", "rtmp"))):
            src = os.path.normpath(os.path.join(BASE, src))
            if not os.path.isfile(src):
                return JSONResponse({"error": f"Video file not found: {src}"}, 400)
    if not src: return JSONResponse({"error": "Choose a video file or enter a stream URL."}, 400)
    c = {"id": cid, "name": name, "lat": lat, "lng": lng, "source": src}
    if temp_path: c["temp"] = temp_path
    if start_time: c["start_time"] = start_time
    CAMS.append(c); CAM[cid] = c
    return {"id": cid}

@app.delete("/api/cameras/{cid}")
def remove_camera(cid: str):
    c = CAM.pop(cid, None)
    if c:
        CAMS.remove(c)
        if c.get("temp"):
            try: os.remove(c["temp"])
            except OSError: pass
    return {"ok": True}

@app.post("/api/target")
async def target(file: UploadFile = File(...)):
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), 1)
    with lock: S["target"] = embed(img); S["sightings"].clear()
    return {"ok": True}

@app.post("/api/start")
def start(thr: float = 0.75):
    if S["target"] is None: return JSONResponse({"error": "Upload a reference photo first."}, 400)
    if not CAMS: return JSONResponse({"error": "Add at least one camera."}, 400)
    with lock: S["thr"] = thr; S["gen"] += 1; gen = S["gen"]; S["sightings"].clear()
    for c in CAMS: threading.Thread(target=worker, args=(c, gen), daemon=True).start()
    return {"ok": True}

@app.post("/api/stop")
def stop():
    S["gen"] += 1; return {"ok": True}

@app.get("/api/route")
def route(lat1: float, lng1: float, lat2: float, lng2: float, mode: str = "foot"):
    return route_segment(lat1, lng1, lat2, lng2, mode)

@app.get("/api/sightings")
def sightings():
    with lock: ss = sorted((dict(s) for s in S["sightings"].values()), key=lambda s: s["first"])
    out = []
    for s in ss:
        c = CAM.get(s["cam"])
        if not c: continue
        s.update(name=c["name"], lat=c["lat"], lng=c["lng"])
        if out and out[-1]["cam"] != s["cam"]:
            dt = (datetime.fromisoformat(s["first"]) - datetime.fromisoformat(out[-1]["last"])).total_seconds()
            if hav(out[-1], s) / max(dt, 1) > MAXV: continue
        out.append(s)
    return out

app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)