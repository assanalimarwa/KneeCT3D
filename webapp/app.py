"""Web app: upload a knee CT (DICOM folder / .zip / .nrrd / .nii.gz) -> 3D bone reconstruction.

Run:  python -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
      (set KNEE_CKPT to choose a checkpoint; defaults to the newest runs/*/best.pt)
"""
import gzip
import io
import os
import shutil
import threading
import traceback
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile as StarletteUploadFile

from knee.config import BONE_COLORS, BONES, ROOT, RUNS_DIR
from knee.inference import KneeReconstructor

JOBS_DIR = ROOT / "webapp_jobs"
STATIC_DIR = Path(__file__).parent / "static"
VOLUME_EXTS = (".nrrd", ".nii", ".nii.gz", ".mha", ".mhd")
MAX_UPLOAD_FILES = 20_000
OUTPUT_FILES = {"knee.glb", "segmentation.nrrd", *(f"{b}.stl" for b in BONES)}
# Slice views: which array axis (x,y,z in LPS) each view cuts through.
VIEW_AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}


def find_checkpoint():
    if os.environ.get("KNEE_CKPT"):
        ckpt = Path(os.environ["KNEE_CKPT"])
        if not ckpt.is_absolute():
            ckpt = ROOT / ckpt
        if not ckpt.exists():
            raise RuntimeError(f"Model file not found: {ckpt}. Run setup.bat (or setup.sh) to download it, "
                               "or download best.pt manually as described in README.md.")
        return ckpt
    if (ROOT / "model" / "best.pt").exists():  # packaged release layout
        return ROOT / "model" / "best.pt"
    ckpts = sorted(RUNS_DIR.glob("*/best.pt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise RuntimeError("No trained model found (model/best.pt). Run setup.bat (or setup.sh) to download it, "
                           "train one (python -m knee.train) or set KNEE_CKPT.")
    return ckpts[-1]


CKPT = find_checkpoint()
reconstructor = KneeReconstructor(CKPT)
executor = ThreadPoolExecutor(max_workers=1)  # one GPU job at a time
jobs = {}
jobs_lock = threading.Lock()

app = FastAPI(title="Knee CT 3D Reconstruction")


def safe_extract(zip_bytes, dest):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise HTTPException(400, "Invalid path in zip archive")
        zf.extractall(dest)


def run_job(job_id, input_path, out_dir):
    def progress(msg):
        with jobs_lock:
            jobs[job_id]["message"] = msg

    try:
        result = reconstructor.reconstruct(input_path, out_dir, progress, save_view=True)
        with jobs_lock:
            jobs[job_id].update(status="done", message="Done", result=result)
    except Exception as e:
        traceback.print_exc()
        with jobs_lock:
            jobs[job_id].update(status="error", message=str(e))
    finally:
        shutil.rmtree(input_path if Path(input_path).is_dir() else Path(input_path).parent,
                      ignore_errors=True)


@app.get("/api/info")
def info():
    return {"checkpoint": str(CKPT.relative_to(ROOT)) if CKPT.is_relative_to(ROOT) else str(CKPT),
            "arch": reconstructor.cfg["arch"], "device": str(reconstructor.device),
            "bones": [{"name": b, "color": "#%02x%02x%02x" % BONE_COLORS[b]} for b in BONES]}


@app.post("/api/reconstruct")
async def reconstruct(request: Request):
    # A DICOM folder is ~1,500-2,500 slices; Starlette's default cap is 1,000 files per form.
    form = await request.form(max_files=MAX_UPLOAD_FILES, max_fields=MAX_UPLOAD_FILES)
    files = [f for f in form.getlist("files") if isinstance(f, StarletteUploadFile)]
    if not files:
        raise HTTPException(400, "No files uploaded")
    job_id = uuid.uuid4().hex[:12]
    in_dir, out_dir = JOBS_DIR / job_id / "input", JOBS_DIR / job_id / "output"
    in_dir.mkdir(parents=True)

    names = [f.filename or "" for f in files]
    if len(files) == 1 and names[0].lower().endswith(".zip"):
        safe_extract(await files[0].read(), in_dir)
        input_path = in_dir
    elif len(files) == 1 and names[0].lower().endswith(VOLUME_EXTS):
        input_path = in_dir / Path(names[0]).name
        input_path.write_bytes(await files[0].read())
    else:  # a set of DICOM slices (e.g. a selected folder)
        for i, f in enumerate(files):
            (in_dir / f"{i:06d}.dcm").write_bytes(await f.read())
        input_path = in_dir

    with jobs_lock:
        jobs[job_id] = {"status": "running", "message": "Queued", "result": None}
    executor.submit(run_job, job_id, input_path, out_dir)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(404, "Unknown job")
        return jobs[job_id]


@app.get("/api/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str):
    path = JOBS_DIR / job_id / "output" / name
    if job_id not in jobs or name not in OUTPUT_FILES or not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path, filename=name)


@app.get("/api/jobs/{job_id}/download")
def job_zip(job_id: str):
    out_dir = JOBS_DIR / job_id / "output"
    if job_id not in jobs or not out_dir.exists():
        raise HTTPException(404, "Unknown job")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in out_dir.iterdir():
            if p.name in OUTPUT_FILES:
                zf.write(p, p.name)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="knee_{job_id}.zip"'})


@lru_cache(maxsize=2)  # the last two opened scans stay in memory (a few hundred MB each)
def load_view(job_id):
    out = JOBS_DIR / job_id / "output"
    return np.load(out / "ct_view.npy"), np.load(out / "label_view.npy")


def orient_slice(vol, view, index):
    """Cut a 2D slice in radiological display order (rows top->bottom, columns left->right):
    axial: anterior up, patient right on the left; coronal: superior up, patient right on the left;
    sagittal: superior up, anterior on the left."""
    if view == "axial":
        return vol[:, :, index].T
    if view == "coronal":
        return vol[:, index, :].T[::-1]
    return vol[index, :, :].T[::-1]


@app.get("/api/jobs/{job_id}/slice/{view}/{index}")
def job_slice(job_id: str, view: str, index: int, request: Request):
    """One slice as raw bytes: int16 HU (little-endian) followed by uint8 labels, both height x width."""
    with jobs_lock:
        done = job_id in jobs and jobs[job_id]["status"] == "done"
    if not done or view not in VIEW_AXIS:
        raise HTTPException(404, "Unknown job or view")
    try:
        ct, label = load_view(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "No slice data for this job")
    if not 0 <= index < ct.shape[VIEW_AXIS[view]]:
        raise HTTPException(404, "Slice out of range")
    img, lab = orient_slice(ct, view, index), orient_slice(label, view, index)
    body = np.ascontiguousarray(img, dtype="<i2").tobytes() + np.ascontiguousarray(lab).tobytes()
    headers = {"X-Width": str(img.shape[1]), "X-Height": str(img.shape[0]), "Cache-Control": "private, max-age=3600"}
    if "gzip" in request.headers.get("accept-encoding", ""):
        body = gzip.compress(body, compresslevel=1)
        headers["Content-Encoding"] = "gzip"
    return Response(body, media_type="application/octet-stream", headers=headers)


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
