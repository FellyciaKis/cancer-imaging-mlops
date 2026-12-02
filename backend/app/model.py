"""Chargement du modèle, prédiction et carte de chaleur Grad-CAM."""
import base64, io, json, threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

_NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _view(img: Image.Image, crop: float) -> Image.Image:
    """Même prétraitement qu'à l'entraînement : redimensionner, puis recadrer au centre."""
    v = img.resize((224, 224))
    if crop < 1.0:
        s = int(224 * crop); o = (224 - s) // 2
        v = v.crop((o, o, o + s, o + s)).resize((224, 224), Image.BILINEAR)
    return v
_LOCK = threading.Lock()


def load(model_dir: str) -> dict:
    d = Path(model_dir)
    meta = json.loads((d / "metadata.json").read_text())
    m = models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    m.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    m.eval()
    return {"model": m, "meta": meta}


def _cam(model, x):
    store = {}

    def fwd(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    h = model.features[-1].register_forward_hook(fwd)
    try:
        model.zero_grad()
        logit = model(x.clone().requires_grad_(True)).squeeze()
        logit.backward()
    finally:
        h.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * store["a"]).sum(1)).squeeze(0).detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    return float(torch.sigmoid(logit).detach()), cam


def _overlay(img: Image.Image, cam: np.ndarray) -> Image.Image:
    base = img.resize((224, 224))
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
    h = np.asarray(heat).astype(np.float32)
    color = np.stack([h, 255 - np.abs(2 * h - 255), 255 - h], axis=-1)
    out = 0.6 * np.asarray(base).astype(np.float32) + 0.4 * color
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def predict(bundle: dict, img: Image.Image):
    view = _view(img, float(bundle["meta"].get("center_crop", 1.0)))
    x = _NORM(view).unsqueeze(0)
    with _LOCK:
        proba, cam = _cam(bundle["model"], x)
    buf = io.BytesIO()
    _overlay(view, cam).save(buf, format="PNG")
    return proba, base64.b64encode(buf.getvalue()).decode()
