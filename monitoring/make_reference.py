"""Construit la distribution de référence des scores du modèle.

Envoie N images du split de validation à l'API (/predict) et enregistre les
scores. Ces appels sont journalisés dans la table `prediction` ; on note donc
l'identifiant maximal atteint pour les exclure ensuite du monitoring.
À relancer après chaque nouveau modèle promu.
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path


def auc(scores, labels):
    """AUC par comparaison de paires (suffisant pour quelques centaines d'images)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def find_upload_field(openapi, path_suffix="/predict", default="file"):
    """Retrouve le nom du champ fichier de /predict dans le schéma OpenAPI."""
    for path, ops in openapi.get("paths", {}).items():
        if not path.endswith(path_suffix) or "post" not in ops:
            continue
        content = ops["post"].get("requestBody", {}).get("content", {})
        schema = content.get("multipart/form-data", {}).get("schema", {})
        if "$ref" in schema:
            name = schema["$ref"].split("/")[-1]
            schema = openapi.get("components", {}).get("schemas", {}).get(name, {})
        for prop, spec in schema.get("properties", {}).items():
            if spec.get("format") == "binary":
                return prop
    return default


def max_prediction_id(dsn):
    from dbutil import fetch_dicts

    return fetch_dicts(dsn, "SELECT COALESCE(MAX(prediction_id), 0) AS m FROM prediction")[0]["m"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--api", default="http://localhost:8081/api")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="reports/reference_scores.json")
    a = ap.parse_args(argv)

    import requests

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
    from dbutil import fetch_dicts

    rows = fetch_dicts(a.dsn, "SELECT path, label FROM image WHERE split = %s", (a.split,))
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.n]
    if not rows:
        sys.exit(f"Aucune image pour le split '{a.split}'.")

    field = find_upload_field(requests.get(f"{a.api}/openapi.json", timeout=30).json())
    scores, labels, commit = [], [], None
    for i, r in enumerate(rows, 1):
        p = Path(r["path"])
        if not p.exists():
            p = Path(a.root) / p
        with open(p, "rb") as f:
            resp = requests.post(f"{a.api}/predict", files={field: (p.name, f, "image/jpeg")}, timeout=120)
        resp.raise_for_status()
        js = resp.json()
        scores.append(float(js["probability"]))
        labels.append(int(r["label"]))
        commit = commit or js.get("model_commit")
        if i % 25 == 0:
            print(f"  {i}/{len(rows)} images envoyées")

    ref = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": a.split,
        "n": len(scores),
        "model_commit": commit,
        "reference_auc": auc(scores, labels),
        "exclude_prediction_id_up_to": max_prediction_id(a.dsn),
        "scores": [round(s, 5) for s in scores],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(ref, indent=1))
    print(f"Référence enregistrée : {a.out} (n={ref['n']}, AUC={ref['reference_auc']})")


if __name__ == "__main__":
    main()
