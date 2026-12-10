"""Validation automatique des données avant entraînement.

Lit la table `image` et bloque le pipeline (code de sortie 1) si les données
sont incohérentes : labels invalides, patient présent dans deux splits,
doublons d'images entre splits, classe absente d'un split, fichiers manquants.
Les avertissements (proportions, déséquilibre entre splits) n'arrêtent pas.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
REQUIRED = ("patient_id", "label", "split", "sha256", "path")


def run_checks(
    rows,
    splits=("train", "val", "test"),
    expected_frac=None,
    frac_tol=0.05,
    rate_tol=0.10,
    min_images=100,
    file_exists=None,
    age_range=(0, 120),
):
    """Renvoie (metrics, details). Fonction pure : testable sans base."""
    errors, warnings = [], []
    n = len(rows)
    if expected_frac is None and set(splits) == set(DEFAULT_FRAC):
        expected_frac = DEFAULT_FRAC

    if n < min_images:
        errors.append(f"seulement {n} image(s) (minimum attendu : {min_images})")

    for field in REQUIRED:
        missing = sum(1 for r in rows if r.get(field) in (None, ""))
        if missing:
            errors.append(f"{missing} image(s) sans valeur pour '{field}'")

    bad_labels = sum(1 for r in rows if r.get("label") not in (0, 1))
    if bad_labels:
        errors.append(f"{bad_labels} label(s) différent(s) de 0/1")

    observed = Counter(r.get("split") for r in rows)
    unknown = {s: c for s, c in observed.items() if s not in splits}
    if unknown:
        errors.append(
            f"splits inattendus {unknown} (attendus : {list(splits)}) "
            "- corrige validate.splits dans params.yaml si les noms diffèrent"
        )

    # Fuite de données : un patient ne doit appartenir qu'à un seul split.
    by_patient = defaultdict(set)
    for r in rows:
        by_patient[r.get("patient_id")].add(r.get("split"))
    leaks = [p for p, s in by_patient.items() if len(s) > 1]
    if leaks:
        errors.append(f"{len(leaks)} patient(s) présent(s) dans plusieurs splits (fuite)")

    # Doublons d'images (même empreinte).
    by_sha = defaultdict(list)
    for r in rows:
        if r.get("sha256"):
            by_sha[r["sha256"]].append(r.get("split"))
    dup_cross = sum(1 for v in by_sha.values() if len(set(v)) > 1)
    dup_same = sum(1 for v in by_sha.values() if len(v) > 1 and len(set(v)) == 1)
    if dup_cross:
        errors.append(f"{dup_cross} image(s) dupliquée(s) entre plusieurs splits (fuite)")
    if dup_same:
        warnings.append(f"{dup_same} image(s) dupliquée(s) à l'intérieur d'un même split")

    # Statistiques par split.
    metrics = {}
    rates = []
    for s in splits:
        part = [r for r in rows if r.get("split") == s]
        size = len(part)
        mal = sum(1 for r in part if r.get("label") == 1)
        metrics[f"{s}_images"] = size
        metrics[f"{s}_malignant_rate"] = round(mal / size, 4) if size else 0.0
        if size == 0:
            errors.append(f"le split '{s}' est vide")
            continue
        if mal == 0 or mal == size:
            errors.append(f"le split '{s}' ne contient qu'une seule classe")
        rates.append(mal / size)
        if expected_frac and n:
            frac = size / n
            if abs(frac - expected_frac.get(s, frac)) > frac_tol:
                warnings.append(
                    f"split '{s}' : {frac:.1%} des images (attendu ~{expected_frac[s]:.0%})"
                )
    if len(rates) > 1 and max(rates) - min(rates) > rate_tol:
        warnings.append(
            f"taux de malins très différent entre splits ({min(rates):.1%} à {max(rates):.1%})"
        )

    # Âges plausibles.
    ages = [r["age_approx"] for r in rows if r.get("age_approx") is not None]
    out_age = sum(1 for a in ages if not (age_range[0] <= a <= age_range[1]))
    if out_age:
        warnings.append(f"{out_age} âge(s) hors de {age_range}")

    # Fichiers présents.
    missing_files = 0
    if file_exists is not None:
        missing_files = sum(1 for r in rows if r.get("path") and not file_exists(r["path"]))
        if missing_files:
            errors.append(f"{missing_files} fichier(s) image introuvable(s)")

    total_mal = sum(1 for r in rows if r.get("label") == 1)
    metrics.update(
        {
            "n_images": n,
            "n_patients": len(by_patient),
            "n_malignant": total_mal,
            "malignant_rate": round(total_mal / n, 4) if n else 0.0,
            "n_missing_files": missing_files,
            "n_errors": len(errors),
            "n_warnings": len(warnings),
            "passed": not errors,
        }
    )
    details = {"errors": errors, "warnings": warnings, "observed_splits": dict(observed)}
    return metrics, details


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--min-images", type=int, default=100)
    ap.add_argument("--frac-tol", type=float, default=0.05)
    ap.add_argument("--rate-tol", type=float, default=0.10)
    ap.add_argument("--check-files", type=int, default=1)
    ap.add_argument("--report", default="reports/validation.json")
    ap.add_argument("--details", default="reports/validation_details.json")
    a = ap.parse_args(argv)

    from dbutil import fetch_dicts

    rows = fetch_dicts(
        a.dsn,
        "SELECT image_id, patient_id, label, split, sha256, path, age_approx, institution FROM image",
    )
    root = Path(a.root)

    def exists(p):
        q = Path(p)
        return q.exists() or (not q.is_absolute() and (root / q).exists())

    metrics, details = run_checks(
        rows,
        splits=tuple(s for s in a.splits.split(",") if s),
        frac_tol=a.frac_tol,
        rate_tol=a.rate_tol,
        min_images=a.min_images,
        file_exists=exists if a.check_files else None,
    )
    for path, payload in ((a.report, metrics), (a.details, details)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    print(
        f"Validation : {metrics['n_images']} images, {metrics['n_patients']} patients, "
        f"{metrics['n_malignant']} malins - {metrics['n_errors']} erreur(s), "
        f"{metrics['n_warnings']} avertissement(s)"
    )
    for e in details["errors"]:
        print("  ERREUR :", e)
    for w in details["warnings"]:
        print("  avertissement :", w)
    if not metrics["passed"]:
        print("Validation ÉCHOUÉE : le pipeline s'arrête avant l'entraînement.")
        return 1
    print("Validation réussie.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
