"""Entraîne MobileNetV3-Small (backbone gelé) sur les images ISIC en base PostgreSQL."""
import argparse, copy, json, os, random, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow, numpy as np, psycopg, torch
from PIL import Image
from sklearn.metrics import roc_auc_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TF_TRAIN = transforms.Compose([
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20), transforms.ColorJitter(0.1, 0.1),
    transforms.ToTensor(), NORM])
TF_EVAL = transforms.Compose([transforms.ToTensor(), NORM])


class DS(Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        path, label = self.rows[i][:2]
        return self.tf(Image.open(path).convert("RGB")), torch.tensor(float(label))


def load_rows(dsn, split, limit, seed):
    with psycopg.connect(dsn) as c, c.cursor() as cur:
        cur.execute("SELECT path, label, institution FROM image WHERE split = %s ORDER BY image_id", (split,))
        rows = cur.fetchall()
    if limit:
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def predict(model, loader):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.sigmoid(model(x).squeeze(1)).numpy())
            ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def best_threshold(y, p):
    """Seuil de Youden (sensibilité + spécificité - 1 maximal) choisi sur la validation."""
    best_t, best_j = 0.5, -1
    for t in np.linspace(0.05, 0.95, 91):
        pred = (p >= t).astype(int)
        j = recall_score(y, pred) + recall_score(y, pred, pos_label=0) - 1
        if j > best_j:
            best_t, best_j = float(t), j
    return best_t


def threshold_for_sensitivity(y, p, target):
    """Plus grand seuil dont la sensibilité (sur la validation) atteint la cible."""
    pos = np.sort(p[y == 1])
    return float(pos[int(np.floor((1 - target) * len(pos)))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.getenv("DB_DSN", "postgresql://cancer:cancer_pwd@localhost:5433/cancerdb"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0, help="limite d'images par split (test rapide)")
    ap.add_argument("--min-auc", type=float, default=float(os.getenv("MIN_AUC", 0.75)))
    ap.add_argument("--out", default="models")
    ap.add_argument("--unfreeze", type=int, default=0, help="nb de derniers blocs du backbone à réentraîner")
    ap.add_argument("--target-sens", type=float, default=0.90)
    ap.add_argument("--force", action="store_true", help="remplacer le modèle même s'il n'est pas meilleur")
    ap.add_argument("--crop", type=float, default=1.0, help="fraction centrale conservée (ex. 0.7)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.crop < 1.0:
        c = [transforms.CenterCrop(int(224 * a.crop)), transforms.Resize((224, 224))]
        globals()["TF_TRAIN"] = transforms.Compose(c + TF_TRAIN.transforms)
        globals()["TF_EVAL"] = transforms.Compose(c + TF_EVAL.transforms)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tr = load_rows(a.dsn, "train", a.limit, a.seed)
    va = load_rows(a.dsn, "val", a.limit, a.seed)
    te = load_rows(a.dsn, "test", a.limit, a.seed)
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    mk = lambda rows, tf, sh: DataLoader(DS(rows, tf), batch_size=a.batch, shuffle=sh, num_workers=4)
    dl_tr, dl_va, dl_te = mk(tr, TF_TRAIN, True), mk(va, TF_EVAL, False), mk(te, TF_EVAL, False)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    for p in model.features.parameters():
        p.requires_grad = False
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    groups = [{"params": model.classifier.parameters(), "lr": a.lr}]
    if a.unfreeze:
        blocks = list(model.features[-a.unfreeze:])
        ps = [p for b in blocks for p in b.parameters()]
        for p in ps:
            p.requires_grad = True
        groups.append({"params": ps, "lr": a.lr / 10})
    opt = torch.optim.Adam(groups)

    n_pos = sum(r[1] for r in tr); n_neg = len(tr) - n_pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1)))

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("cancer-imaging")
    with mlflow.start_run():
        mlflow.log_params({"epochs": a.epochs, "batch": a.batch, "lr": a.lr, "seed": a.seed,
                           "model": "mobilenet_v3_small", "frozen_backbone": True})
        best_auc, best_state = -1.0, None
        for ep in range(1, a.epochs + 1):
            model.train()
            model.features.eval()   # backbone gelé : BatchNorm en mode évaluation
            if a.unfreeze:
                model.features[-a.unfreeze:].train()
            total = 0.0
            for x, y in dl_tr:
                opt.zero_grad()
                loss = loss_fn(model(x).squeeze(1), y)
                loss.backward(); opt.step()
                total += loss.item() * len(y)
            p, y = predict(model, dl_va)
            auc = roc_auc_score(y, p)
            print(f"epoch {ep}: loss={total/len(tr):.4f} val_auc={auc:.4f}")
            mlflow.log_metrics({"train_loss": total / len(tr), "val_auc": auc}, step=ep)
            if auc > best_auc:
                best_auc, best_state = auc, copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        pv, yv = predict(model, dl_va)
        thr = best_threshold(yv, pv)

        if best_auc < a.min_auc:
            print(f"ECHEC du contrôle qualité : val_auc={best_auc:.3f} < {a.min_auc}")
            mlflow.log_metric("quality_gate_passed", 0)
            sys.exit(1)

        pt, yt = predict(model, dl_te)      # test utilisé UNE seule fois, à la fin
        pred = (pt >= thr).astype(int)
        inst = np.array([r[2] or "?" for r in te])
        for g in sorted(set(inst)):
            k = inst == g
            if yt[k].sum() > 0 and (1 - yt[k]).sum() > 0:
                print(f"  {g}: n={k.sum()} malins={int(yt[k].sum())} auc={roc_auc_score(yt[k], pt[k]):.3f} sens={recall_score(yt[k], pred[k]):.3f}")
        thr90 = threshold_for_sensitivity(yv, pv, a.target_sens)
        pred90 = (pt >= thr90).astype(int)
        res = {"val_auc": float(best_auc), "test_auc": float(roc_auc_score(yt, pt)),
               "threshold": thr, "test_sensitivity": float(recall_score(yt, pred)),
               "test_specificity": float(recall_score(yt, pred, pos_label=0)),
               "threshold_screening": thr90,
               "test_sensitivity_screening": float(recall_score(yt, pred90)),
               "test_specificity_screening": float(recall_score(yt, pred90, pos_label=0))}
        print(res)
        mlflow.log_metrics(res); mlflow.log_metric("quality_gate_passed", 1)

        try:
            commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:
            commit = "unknown"
        old = Path(a.out) / "metadata.json"
        if old.exists() and not a.force:
            prev = json.loads(old.read_text()).get("val_auc", 0)
            if best_auc <= prev:
                print(f"Pas de promotion : val_auc={best_auc:.4f} <= modèle actuel {prev:.4f}")
                mlflow.log_metric("promoted", 0)
                return
        out = Path(a.out); out.mkdir(exist_ok=True)
        torch.save(model.state_dict(), out / "model.pt")
        meta = {**res, "git_commit": commit, "model": "mobilenet_v3_small", "input_size": 224,
                "trained_at": datetime.now(timezone.utc).isoformat(), "epochs": a.epochs, "center_crop": a.crop}
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
        mlflow.log_artifact(str(out / "metadata.json"))

        with psycopg.connect(a.dsn) as c, c.cursor() as cur:
            cur.execute("INSERT INTO modele (version, commit_git, auc_val, sensibilite) VALUES (%s,%s,%s,%s)",
                        (f"v{datetime.now():%Y%m%d%H%M}", commit, res["val_auc"], res["test_sensitivity"]))
        print("Modèle enregistré dans models/ et dans la table modele.")


if __name__ == "__main__":
    main()
