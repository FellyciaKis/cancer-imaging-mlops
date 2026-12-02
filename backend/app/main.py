import hashlib, io, os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from . import model as M

DISCLAIMER = "Outil pédagogique : ne constitue pas un diagnostic médical."
state: dict = {}


@asynccontextmanager
async def lifespan(_app):
    state["bundle"] = M.load(os.getenv("MODEL_DIR", "models"))
    yield
    state.clear()


app = FastAPI(title="Cancer imaging API", version="1.0.0", lifespan=lifespan)


class PredictResponse(BaseModel):
    probability: float
    suspect_standard: bool
    suspect_screening: bool
    threshold_standard: float
    threshold_screening: float
    gradcam_png_base64: str
    model_commit: str
    disclaimer: str


def _log(meta: dict, sha: str, proba: float) -> None:
    dsn = os.getenv("DB_DSN")
    if not dsn:
        return
    try:
        import psycopg
        with psycopg.connect(dsn, connect_timeout=2) as c, c.cursor() as cur:
            cur.execute(
                "INSERT INTO prediction (modele_id, image_sha256, proba_maligne) VALUES "
                "((SELECT modele_id FROM modele WHERE commit_git = %s ORDER BY modele_id DESC LIMIT 1), %s, %s)",
                (meta.get("git_commit"), sha, proba))
    except Exception:
        pass  # la journalisation ne doit jamais bloquer une prédiction


@app.get("/health")
def health():
    return {"status": "ok", "model_commit": state["bundle"]["meta"].get("git_commit", "unknown")}


@app.get("/model-info")
def model_info():
    return state["bundle"]["meta"]


@app.post("/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...)):
    data = file.file.read()
    if len(data) > 10_000_000:
        raise HTTPException(413, "Image trop volumineuse (max 10 Mo)")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Fichier image illisible")
    b = state["bundle"]
    meta = b["meta"]
    proba, cam_png = M.predict(b, img)
    thr = float(meta.get("threshold", 0.5))
    thr_s = float(meta.get("threshold_screening", thr))
    _log(meta, hashlib.sha256(data).hexdigest(), proba)
    return PredictResponse(
        probability=proba, suspect_standard=proba >= thr, suspect_screening=proba >= thr_s,
        threshold_standard=thr, threshold_screening=thr_s, gradcam_png_base64=cam_png,
        model_commit=str(meta.get("git_commit", "unknown")), disclaimer=DISCLAIMER)
