"""Crée un modèle factice (poids aléatoires) pour les tests de fumée de la CI."""
import json, sys
from pathlib import Path

import torch
from torch import nn
from torchvision import models

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
m = models.mobilenet_v3_small(weights=None)
m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
torch.save(m.state_dict(), out / "model.pt")
(out / "metadata.json").write_text(json.dumps(
    {"git_commit": "ci-dummy", "threshold": 0.3, "threshold_screening": 0.2,
     "val_auc": 0.0, "center_crop": 0.7}))
