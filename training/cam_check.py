"""Où regarde le modèle ? Part de la carte Grad-CAM située sur les bords vs le centre, par classe."""
import sys
import numpy as np, psycopg
from PIL import Image
sys.path.insert(0, "backend")
from app import model as M

DSN = "postgresql://cancer:cancer_pwd@localhost:5433/cancerdb"
N = 60
b = M.load(sys.argv[1] if len(sys.argv) > 1 else "models")
ring = np.ones((7, 7), bool); ring[1:6, 1:6] = False       # bord = anneau extérieur (24 cases sur 49)

res, grid = {}, {0: [], 1: []}
with psycopg.connect(DSN) as c, c.cursor() as cur:
    for label in (0, 1):
        cur.execute("SELECT path FROM image WHERE split='test' AND label=%s ORDER BY md5(image_id) LIMIT %s", (label, N))
        border, center = [], []
        for (path,) in cur.fetchall():
            img = Image.open(path).convert("RGB")
            img = M._view(img, float(b["meta"].get("center_crop", 1.0)))
            _, cam = M._cam(b["model"], M._NORM(img).unsqueeze(0))
            tot = cam.sum() + 1e-8
            border.append(cam[ring].sum() / tot)
            center.append(cam[2:5, 2:5].sum() / tot)
            if len(grid[label]) < 6:
                grid[label].append(M._overlay(img, cam))
        res[label] = (np.mean(border), np.mean(center), np.mean(np.array(border) > 0.6))

for label, name in ((0, "bénins"), (1, "malins")):
    bo, ce, hi = res[label]
    print(f"{name}: part de la carte sur les BORDS = {bo:.2f} | sur le CENTRE (3x3) = {ce:.2f} | images avec >60 % sur les bords = {hi:.0%}")
print("Repère si l'attention était uniforme : bords 0.49, centre 0.18")

W = Image.new("RGB", (224 * 6, 224 * 2))
for r, label in enumerate((0, 1)):
    for k, im in enumerate(grid[label]):
        W.paste(im, (224 * k, 224 * r))
W.save("cam_grid.png")
print("Grille enregistrée : cam_grid.png (ligne 1 = bénins, ligne 2 = malins)")
