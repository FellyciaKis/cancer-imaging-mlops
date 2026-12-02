import glob, json, subprocess
stats = {}
for f in sorted(glob.glob("data/external/*/*.jpg")):
    out = subprocess.run(["curl", "-s", "-F", f"file=@{f}", "http://localhost:8081/api/predict"],
                         capture_output=True, text=True).stdout
    d = json.loads(out)
    cls = f.split("/")[2]
    s = stats.setdefault(cls, {"n": 0, "std": 0, "scr": 0, "scores": []})
    s["n"] += 1; s["std"] += d["suspect_standard"]; s["scr"] += d["suspect_screening"]; s["scores"].append(d["probability"])
for cls, s in stats.items():
    sc = sorted(s["scores"])
    print(f"{cls:6s} n={s['n']:3d}  signalés (standard) : {s['std']:3d}  signalés (dépistage) : {s['scr']:3d}  score médian : {sc[len(sc)//2]:.3f}")
