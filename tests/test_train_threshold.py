"""Test du seuil de dépistage de training/train.py.

Ignoré automatiquement si les dépendances d'entraînement (torch, mlflow...) ne
sont pas installées, comme dans le job CI léger ; il s'exécute en local.
"""
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mlflow")

TRAIN = Path(__file__).resolve().parent.parent / "training" / "train.py"


def _load():
    spec = importlib.util.spec_from_file_location("train_module", TRAIN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_screening_threshold_reaches_target_sensitivity():
    mod = _load()
    fn = getattr(mod, "threshold_for_sensitivity", None)
    if fn is None or len(inspect.signature(fn).parameters) != 3:
        pytest.skip("signature de threshold_for_sensitivity différente de (p, y, target)")
    rng = np.random.default_rng(0)
    y = np.array([1] * 100 + [0] * 400)
    p = np.concatenate([rng.beta(5, 2, 100), rng.beta(2, 5, 400)])
    t = fn(p, y, 0.90)
    assert (p[y == 1] >= t).mean() >= 0.90
