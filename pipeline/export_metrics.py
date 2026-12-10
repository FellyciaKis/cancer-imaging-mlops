"""Extrait les métriques du modèle (models/metadata.json) vers reports/metrics.json,
fichier suivi par `dvc metrics` (comparaison entre versions)."""
import argparse
import json
from pathlib import Path


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[key] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--out", default="reports/metrics.json")
    a = ap.parse_args(argv)
    meta = json.loads((Path(a.model_dir) / "metadata.json").read_text())
    flat = flatten(meta)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(flat, indent=2, ensure_ascii=False))
    nums = {k: v for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    print("Métriques exportées :", ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in nums.items()))


if __name__ == "__main__":
    main()
