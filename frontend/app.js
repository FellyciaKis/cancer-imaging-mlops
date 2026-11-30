const $ = (id) => document.getElementById(id);
const input = $("file"), drop = $("drop"), btn = $("go"), msg = $("msg");
let current = null;

function setFile(f) {
  if (!f) return;
  if (!f.type.startsWith("image/")) { msg.textContent = "Choisissez un fichier image (JPEG ou PNG)."; return; }
  current = f;
  msg.textContent = "";
  $("orig").src = URL.createObjectURL(f);
  $("images").hidden = false;
  $("camcard").hidden = true;
  $("result").hidden = true;
  btn.disabled = false;
}

input.addEventListener("change", () => setFile(input.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  setFile(e.dataTransfer.files[0]);
});

function setVerdict(id, flag, thr) {
  const el = $(id);
  el.textContent = (flag ? "Signal élevé" : "Signal faible") + " (seuil " + thr.toFixed(2) + ")";
  el.className = "badge " + (flag ? "hi" : "lo");
}

function show(d) {
  const pct = (d.probability * 100).toFixed(1);
  $("proba").textContent = pct + " %";
  $("bar").style.width = pct + "%";
  setVerdict("v-std", d.suspect_standard, d.threshold_standard);
  setVerdict("v-scr", d.suspect_screening, d.threshold_screening);
  $("cam").src = "data:image/png;base64," + d.gradcam_png_base64;
  $("camcard").hidden = false;
  $("commit").textContent = d.model_commit;
  $("result").hidden = false;
}

btn.addEventListener("click", async () => {
  if (!current) return;
  btn.disabled = true;
  msg.textContent = "Analyse en cours…";
  const fd = new FormData();
  fd.append("file", current);
  try {
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || "Erreur " + r.status);
    }
    show(await r.json());
    msg.textContent = "";
  } catch (e) {
    msg.textContent = "Échec : " + e.message;
  } finally {
    btn.disabled = false;
  }
});

fetch("/api/model-info").then((r) => r.json()).then((m) => {
  const f = (x) => (typeof x === "number" ? x.toFixed(2) : "–");
  $("commit").textContent = m.git_commit || "–";
  $("info").textContent = "AUC validation " + f(m.val_auc) + " · AUC test " + f(m.test_auc);
}).catch(() => {});
