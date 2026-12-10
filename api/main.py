"""Web app backend: site map jobs over HTTP.

    .venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000      # from the project folder

The model is loaded once at start-up (and warmed up), so a job only pays for the prediction.
Jobs run one at a time in a background thread (shared GPU, 5 GB cap); others wait in a queue.

  GET  /api/health                  device, model, limits
  GET  /api/check?lat=&lon=&size_m= new_site: true if the one-time Google download is needed
  POST /api/jobs                    {lat, lon, size_m, place?} -> job
  GET  /api/jobs/{id}               status, stage, Google download %, result (summary, bounds, files)
  GET  /api/sites/{site}/{file}     map PNG / PDF / GeoJSON, satellite image, category overlay

If web/dist exists (npm run build), the React app is served at /.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import json  # noqa: E402
import logging  # noqa: E402
import queue  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import uuid  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402

import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.imagery import NoImageryError  # noqa: E402
from src.model import load_model  # noqa: E402
from src.predict import predict_big  # noqa: E402
from src.resources import get_device_or_cpu  # noqa: E402
from src.sitemap import STAGES, is_new_site, make_site_map  # noqa: E402

LOG_DIR = ROOT / "outputs" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOG_DIR / "api.log"), logging.StreamHandler()])
log = logging.getLogger("api")

FILES = {"site_map.png": "image/png", "site_map.pdf": "application/pdf",
         "site_map.geojson": "application/geo+json", "site.geojson": "application/geo+json",
         "site_image.png": "image/png", "site_categories.png": "image/png"}

state = {"model": None, "device": None}
jobs = {}
job_queue = queue.Queue()
lock = threading.Lock()


def site_name(lat, lon, size_m):
    return f"{lat:.5f}_{lon:.5f}_{int(size_m)}m"


def _update(job, **kw):
    with lock:
        job.update(kw)


def _run(job):
    p = job["params"]
    name = site_name(p["lat"], p["lon"], p["size_m"])

    def progress(stage, fraction=None, note=None):
        with lock:
            cur = job["stage"]
            if stage == "google":
                if fraction is not None:
                    job["google_pct"] = round(fraction * 100, 1)
                if note == "waiting" and cur not in (None, "google"):
                    job["done"].append(cur)
                    job["stage"] = "google"
                elif cur is None:
                    job["stage"] = "google"
            elif stage == "image" and cur == "image":   # tile update: only the counter changes
                if note:
                    done, total = (int(v) for v in note.split("/"))
                    job["image_tiles"] = {"done": done, "total": total}
            else:
                if cur not in (None, "google") and cur not in job["done"]:
                    job["done"].append(cur)
                if cur == "google" and job["google_pct"] is not None and job["google_pct"] >= 100:
                    job["done"].append("google")
                job["stage"] = stage

    _update(job, status="running", started=time.time())
    log.info("job %s start %s", job["id"], p)
    try:
        result = make_site_map(p["lat"], p["lon"], name=name, size_m=p["size_m"], place=p.get("place"),
                               out=config.WEB_OUTPUTS / name, model=state["model"],
                               device=state["device"], progress=progress)
        _update(job, status="done", stage="done", result=result, google_pct=100 if job["new_site"] else None)
        log.info("job %s done in %ss %s", job["id"], result["seconds"], result["timings"])
    except Exception as e:
        log.error("job %s failed: %s\n%s", job["id"], e, traceback.format_exc())
        _update(job, status="error", error=_friendly(e))


def _friendly(e):
    msg = str(e)
    if isinstance(e, NoImageryError):
        return msg
    if "tile" in msg and "failed" in msg:
        return "Could not download the satellite image (no internet, or no imagery here). Try again later."
    if "out of memory" in msg.lower():
        return "The shared GPU is out of memory right now. Try again in a few minutes or with a smaller area."
    return msg or e.__class__.__name__


def _worker():
    while True:
        job = job_queue.get()
        try:
            _run(job)
        finally:
            job_queue.task_done()


@asynccontextmanager
async def lifespan(app):
    t = time.time()
    state["device"] = get_device_or_cpu()
    state["model"] = load_model(str(config.MAP_MODEL), state["device"])
    predict_big(state["model"], np.zeros((512, 512, 3), np.uint8), state["device"])   # warm-up
    log.info("model %s on %s ready in %.1fs", config.MAP_MODEL.name, state["device"], time.time() - t)
    threading.Thread(target=_worker, daemon=True).start()
    yield


app = FastAPI(title="Site map API", lifespan=lifespan)


class JobIn(BaseModel):
    lat: float = Field(ge=-85, le=85)
    lon: float = Field(ge=-180, le=180)
    size_m: float = Field(default=config.WEB_DEFAULT_SIZE_M, ge=config.WEB_MIN_SIZE_M, le=config.WEB_MAX_SIZE_M)
    place: str | None = Field(default=None, max_length=80)
    reuse: bool = True   # return the saved result if this exact site was made before


def _public(job):
    with lock:
        j = {k: v for k, v in job.items() if k != "params"}
        j.update(job["params"])
    if j["status"] == "queued":
        j["queue_position"] = sum(1 for o in list(job_queue.queue) if o is not job) + 1
    if j["status"] == "running" and j.get("started"):
        j["elapsed"] = round(time.time() - j["started"], 1)
    return j


@app.get("/api/health")
def health():
    return {"ok": state["model"] is not None, "device": str(state["device"]), "model": config.MAP_MODEL.name,
            "size_m": {"min": config.WEB_MIN_SIZE_M, "max": config.WEB_MAX_SIZE_M,
                       "default": config.WEB_DEFAULT_SIZE_M},
            "stages": STAGES, "queued": job_queue.qsize(),
            "styles": {"use": config.MAP_USE_COLORS, "landcover": config.MAP_LANDCOVER,
                       "roads": {k: {"color": v["color"], "label": v["label"]} for k, v in config.MAP_ROADS.items()},
                       "building_edge": config.MAP_BUILDING_EDGE}}


@app.get("/api/check")
def check(lat: float, lon: float, size_m: float = config.WEB_DEFAULT_SIZE_M):
    return {"new_site": is_new_site(lat, lon, size_m),
            "saved": (config.WEB_OUTPUTS / site_name(lat, lon, size_m) / "result.json").exists()}


@app.post("/api/jobs")
def create_job(body: JobIn):
    p = body.model_dump()
    name = site_name(p["lat"], p["lon"], p["size_m"])
    saved = config.WEB_OUTPUTS / name / "result.json"
    job = {"id": uuid.uuid4().hex[:12], "params": p, "status": "queued", "stage": None, "google_pct": None,
           "image_tiles": None,
           "new_site": False, "result": None, "error": None, "created": time.time(), "done": []}
    if p["reuse"] and saved.exists():
        result = json.loads(saved.read_text())
        if result.get("place") == (p["place"] or result.get("place")):
            job.update(status="done", stage="done", result=result, reused=True)
            jobs[job["id"]] = job
            return _public(job)
    job["new_site"] = is_new_site(p["lat"], p["lon"], p["size_m"])
    jobs[job["id"]] = job
    job_queue.put(job)
    return _public(job)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "No such job (the server may have restarted).")
    return _public(jobs[job_id])


@app.get("/api/sites/{site}/{file}")
def site_file(site: str, file: str):
    if file not in FILES or "/" in site or ".." in site:
        raise HTTPException(404)
    path = config.WEB_OUTPUTS / site / file
    if not path.exists():
        raise HTTPException(404)
    disposition = "inline" if file.endswith((".png", ".pdf")) else "attachment"
    return FileResponse(path, media_type=FILES[file], filename=f"{site}_{file}",
                        content_disposition_type=disposition)


DIST = ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
