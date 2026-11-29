import io, json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn
from torchvision import models


@pytest.fixture()
def client(tmp_path, monkeypatch):
    m = models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    torch.save(m.state_dict(), tmp_path / "model.pt")
    (tmp_path / "metadata.json").write_text(json.dumps(
        {"git_commit": "test", "threshold": 0.3, "threshold_screening": 0.2, "val_auc": 0.8}))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("DB_DSN", raising=False)
    from app.main import app
    with TestClient(app) as c:
        yield c


def _png():
    buf = io.BytesIO()
    Image.fromarray(np.random.randint(0, 255, (300, 200, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_commit"] == "test"


def test_predict(client):
    r = client.post("/predict", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 200
    d = r.json()
    assert 0 <= d["probability"] <= 1 and d["gradcam_png_base64"]


def test_bad_file(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
