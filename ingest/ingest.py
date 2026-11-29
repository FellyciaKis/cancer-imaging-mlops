"""Échantillonne des images ISIC, les redimensionne, découpe PAR PATIENT et remplit PostgreSQL."""
import argparse, hashlib, sys
from pathlib import Path

import pandas as pd
import psycopg
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

# Noms de colonnes possibles selon la version des métadonnées ISIC
ALIASES = {
    "image_id": ["isic_id", "image_name", "image_id"],
    "patient_id": ["patient_id", "lesion_id"],
    "label": ["diagnosis_1", "benign_malignant", "target"],
    "diagnosis": ["diagnosis_3", "diagnosis", "diagnosis_1", "dx"],
    "age": ["age_approx", "age"],
    "sex": ["sex"],
    "site": ["anatom_site_1", "anatom_site_general", "anatom_site_general_challenge", "localization"],
}

def pick(df, key):
    for c in ALIASES[key]:
        if c in df.columns:
            return c
    return None

def to_label(v):
    s = str(v).strip().lower()
    if s in ("malignant", "1", "1.0", "true"):
        return 1
    if s in ("benign", "0", "0.0", "false"):
        return 0
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--institution", default=None)
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dsn", default="postgresql://cancer:cancer_pwd@localhost:5433/cancerdb")
    a = ap.parse_args()

    df = pd.read_csv(a.meta)
    print("Colonnes du CSV :", list(df.columns))
    cols = {k: pick(df, k) for k in ALIASES}
    if not cols["image_id"] or not cols["label"]:
        sys.exit(f"Colonnes id/label introuvables : {cols}")

    df["_label"] = df[cols["label"]].map(to_label)
    df = df.dropna(subset=["_label"]).copy()
    df["_label"] = df["_label"].astype(int)

    # Images réellement présentes sur le disque
    files = {p.stem: p for p in Path(a.images).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    df = df[df[cols["image_id"]].isin(files)].copy()
    if a.ids_file:
        keep = set(Path(a.ids_file).read_text().split())
        df = df[df[cols["image_id"]].isin(keep)].copy()
        print("Filtre ids-file ->", len(df), "lignes")
    if a.institution:
        df = df[df["attribution"].fillna("").str.contains(a.institution, case=False)].copy()
        print("Filtre institution:", a.institution, "->", len(df), "lignes")
    if df.empty:
        sys.exit("Aucune image du CSV trouvée dans le dossier images.")

    # Échantillon : on garde tous les malins disponibles (rares), on complète avec des bénins
    mal = df[df["_label"] == 1]
    ben = df[df["_label"] == 0]
    n_mal = min(len(mal), a.n // 4)
    n_ben = min(len(ben), a.n - n_mal)
    df = pd.concat([mal.sample(n_mal, random_state=a.seed), ben.sample(n_ben, random_state=a.seed)])
    print(f"Échantillon : {n_mal} malins, {n_ben} bénins")

    pid = cols["patient_id"]
    if pid is None:
        print("ATTENTION : pas de patient_id, chaque image = un patient (risque de fuite).")
        df["_patient"] = df[cols["image_id"]]
    else:
        df["_patient"] = df[pid].fillna(df[cols["image_id"]]).astype(str)

    # Découpage 70/15/15 PAR PATIENT
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=a.seed)
    tr_idx, tmp_idx = next(gss.split(df, groups=df["_patient"]))
    tmp = df.iloc[tmp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=a.seed)
    va_idx, te_idx = next(gss2.split(tmp, groups=tmp["_patient"]))
    df["_split"] = "train"
    df.iloc[tmp_idx[va_idx], df.columns.get_loc("_split")] = "val"
    df.iloc[tmp_idx[te_idx], df.columns.get_loc("_split")] = "test"

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    patients, images = {}, []
    for _, r in df.iterrows():
        iid = str(r[cols["image_id"]])
        dst = out / f"{iid}.jpg"
        if not dst.exists():
            Image.open(files[iid]).convert("RGB").resize((a.size, a.size)).save(dst, quality=92)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        sex = r[cols["sex"]] if cols["sex"] and pd.notna(r[cols["sex"]]) else None
        patients[r["_patient"]] = sex
        age = r[cols["age"]] if cols["age"] and pd.notna(r[cols["age"]]) else None
        images.append((
            iid, r["_patient"], int(r["_label"]),
            str(r[cols["diagnosis"]]) if cols["diagnosis"] and pd.notna(r[cols["diagnosis"]]) else None,
            int(age) if age is not None else None,
            str(r[cols["site"]]) if cols["site"] and pd.notna(r[cols["site"]]) else None,
            str(dst), sha, r["_split"],
            (str(r["attribution"])[:30] if pd.notna(r.get("attribution")) else None),
        ))

    with psycopg.connect(a.dsn) as conn, conn.cursor() as cur:
        cur.executemany("INSERT INTO patient VALUES (%s,%s) ON CONFLICT DO NOTHING", list(patients.items()))
        cur.executemany(
            "INSERT INTO image (image_id,patient_id,label,diagnosis,age_approx,site,path,sha256,split,institution) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", images)
    print(f"{len(images)} images insérées.")

if __name__ == "__main__":
    main()
