"""Sélection appariée par institution (rapport bénin/malin constant) + téléchargement par identifiants."""
import argparse, subprocess, sys
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta", default="data/raw/meta.csv")
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--ratio", type=int, default=4)
ap.add_argument("--batch", type=int, default=40)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out-ids", default="data/raw/matched_ids.txt")
a = ap.parse_args()

m = pd.read_csv(a.meta, low_memory=False)
m = m[m["diagnosis_1"].isin(["Benign", "Malignant"])]
parts = []
for inst, g in m.groupby("attribution"):
    mal = g[g.diagnosis_1 == "Malignant"]
    ben = g[g.diagnosis_1 == "Benign"]
    k = min(len(ben), a.ratio * len(mal))
    print(f"{inst[:40]:40s} malins={len(mal):4d} benins={k:4d}")
    parts += [mal, ben.sample(k, random_state=a.seed)]
ids = pd.concat(parts)["isic_id"].tolist()
Path(a.out_ids).write_text("\n".join(ids))

have = {p.stem for p in Path(a.raw).rglob("*.jpg")}
todo = [i for i in ids if i not in have]
print(f"{len(ids)} images sélectionnées, {len(todo)} à télécharger")
dest = Path(a.raw) / "matched"
for s in range(0, len(todo), a.batch):
    chunk = todo[s:s + a.batch]
    q = " OR ".join(f"isic_id:{i}" for i in chunk)
    r = subprocess.run(["isic", "image", "download", "-c", "70", "-s", q, str(dest)])
    if r.returncode != 0:
        sys.exit(f"échec du lot commençant à {s}")
    print(f"  {min(s + a.batch, len(todo))}/{len(todo)}")
