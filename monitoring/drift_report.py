"""Rapport de monitoring : compare les scores des prédictions réelles (table
`prediction`) à la distribution de référence (validation).

Indicateurs : PSI (stabilité de population), statistique de Kolmogorov-Smirnov,
taux de cas au-dessus du seuil de dépistage. Produit reports/drift.json et
reports/drift.html.
"""
import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PSI_WARN, PSI_ALERT = 0.10, 0.25


BINS = 5  # peu de classes : stable avec quelques centaines de prédictions


def psi(ref, cur, bins=BINS, eps=1e-4):
    ref = np.asarray(ref, float)
    cur = np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(0, 1, bins + 1)
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_stat(a, b):
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / len(a)
    cdf_b = np.searchsorted(b, allv, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_critical(n, m):
    return 1.628 * float(np.sqrt((n + m) / (n * m)))  # seuil à 1 %


def assess(ref, cur, threshold=None, min_n=30):
    out = {"n_reference": len(ref), "n_production": len(cur)}
    if len(cur) < min_n:
        out.update(status="INSUFFISANT", message=f"Moins de {min_n} prédictions en production : pas assez pour conclure.")
        return out
    p, k = psi(ref, cur), ks_stat(ref, cur)
    kc = ks_critical(len(ref), len(cur))
    # Le PSI est biaisé vers le haut sur de petits échantillons : on relève les seuils du bruit attendu.
    noise = (BINS - 1) * (1 / len(ref) + 1 / len(cur))
    out["psi_noise_floor"] = round(noise, 4)
    if p >= PSI_ALERT + noise:
        status = "ALERTE"
    elif p >= PSI_WARN + noise or k > kc:
        status = "ATTENTION"
    else:
        status = "OK"
    out.update(
        status=status,
        psi=round(p, 4),
        ks=round(k, 4),
        ks_critical=round(kc, 4),
        mean_reference=round(float(np.mean(ref)), 4),
        mean_production=round(float(np.mean(cur)), 4),
    )
    if threshold is not None:
        out["threshold"] = threshold
        out["rate_above_threshold_reference"] = round(float(np.mean(np.asarray(ref) >= threshold)), 4)
        out["rate_above_threshold_production"] = round(float(np.mean(np.asarray(cur) >= threshold)), 4)
    return out


def _hist(values, bins=10):
    h = np.histogram(values, bins=np.linspace(0, 1, bins + 1))[0]
    return (h / max(len(values), 1)).tolist()


def build_html(summary, ref, cur, per_day):
    colors = {"OK": "#1a7f4b", "ATTENTION": "#b7791f", "ALERTE": "#c53030", "INSUFFISANT": "#4a5568"}
    color = colors.get(summary["status"], "#4a5568")
    hr, hc = _hist(ref), (_hist(cur) if len(cur) else [0] * 10)
    top = max(max(hr), max(hc), 0.01)
    bars = []
    for i, (x, y) in enumerate(zip(hr, hc)):
        bars.append(f'<rect x="{20 + i * 40}" y="{150 - 130 * x / top:.1f}" width="16" height="{130 * x / top:.1f}" fill="#94a3b8"/>')
        bars.append(f'<rect x="{37 + i * 40}" y="{150 - 130 * y / top:.1f}" width="16" height="{130 * y / top:.1f}" fill="#2563eb"/>')
        bars.append(f'<text x="{37 + i * 40}" y="168" font-size="10" text-anchor="middle">{i / 10:.1f}</text>')
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in summary.items()
        if k not in ("status", "message")
    )
    days = "".join(f"<tr><td>{html.escape(str(d))}</td><td>{n}</td></tr>" for d, n in sorted(per_day.items()))
    msg = html.escape(summary.get("message", ""))
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Monitoring DermaScope</title>
<style>body{{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#1e293b}}
table{{border-collapse:collapse;margin:1rem 0}}td{{border:1px solid #cbd5e1;padding:.3rem .7rem}}
.badge{{display:inline-block;color:#fff;background:{color};padding:.3rem .8rem;border-radius:6px;font-weight:600}}
small{{color:#64748b}}</style></head><body>
<h1>Monitoring du modèle</h1>
<p>Statut : <span class="badge">{html.escape(summary['status'])}</span> {msg}</p>
<h2>Distribution des scores</h2>
<svg width="440" height="180"><g>{''.join(bars)}</g></svg>
<p><small>Gris : référence (validation). Bleu : production.</small></p>
<h2>Indicateurs</h2><table>{rows}</table>
<h2>Prédictions par jour</h2><table>{days or '<tr><td colspan=2>aucune</td></tr>'}</table>
<p><small>PSI &lt; 0,10 stable, 0,10 à 0,25 à surveiller, &gt; 0,25 dérive. Les images envoyées par les
utilisateurs n'ont pas de vérité terrain : une dérive signale un changement de population ou de
qualité d'image, pas une baisse mesurée de performance.</small></p></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--reference", default="reports/reference_scores.json")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--out-json", default="reports/drift.json")
    ap.add_argument("--out-html", default="reports/drift.html")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
    from dbutil import fetch_dicts

    refd = json.loads(Path(a.reference).read_text())
    rows = fetch_dicts(
        a.dsn,
        "SELECT prediction_id, proba_maligne, date_pred FROM prediction WHERE prediction_id > %s ORDER BY prediction_id",
        (refd.get("exclude_prediction_id_up_to", 0),),
    )
    cur = [float(r["proba_maligne"]) for r in rows]
    per_day = Counter(str(r["date_pred"])[:10] for r in rows)

    threshold = None
    meta = Path(a.model_dir) / "metadata.json"
    if meta.exists():
        threshold = json.loads(meta.read_text()).get("threshold_screening")

    summary = assess(refd["scores"], cur, threshold, a.min_n)
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    Path(a.out_html).write_text(build_html(summary, refd["scores"], cur, per_day))
    print(f"Statut : {summary['status']} (n_prod={summary['n_production']})  -> {a.out_html}")


if __name__ == "__main__":
    main()
