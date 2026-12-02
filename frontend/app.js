"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
const MAX_BYTES = 10 * 1024 * 1024;
const nf = (x) => x.toLocaleString("fr-FR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
let current = null;
let modelInfo = {};

/* ---------- Contenu du rapport, par niveau ---------- */
function statsSentence() {
  const s = modelInfo.test_sensitivity_screening, p = modelInfo.test_specificity_screening;
  if (typeof s !== "number" || typeof p !== "number") return null;
  return "Sur les images de test, le réglage « dépistage » du modèle repère environ " + Math.round(s * 100) +
    " % des lésions malignes (il en manque donc environ " + Math.round((1 - s) * 100) +
    " %), mais signale aussi à tort environ " + Math.round((1 - p) * 100) + " % des lésions bénignes.";
}

const LEVELS = {
  high: {
    icon: "!", title: "Signal élevé",
    lead: "Le modèle a repéré dans cette image des caractéristiques proches de celles de lésions malignes de son jeu d'entraînement.",
    interp: [
      "Cela ne veut pas dire que vous avez un cancer de la peau. Un signal élevé est surtout une bonne raison de faire examiner cette lésion par un professionnel.",
      "Ce modèle signale volontairement beaucoup de lésions, afin d'en manquer le moins possible : une grande partie des lésions signalées s'avèrent bénignes après examen.",
    ],
    actions: [
      ["Consultez un dermatologue", "Prenez rendez-vous sans trop attendre. Si la lésion change rapidement, saigne, démange ou ne cicatrise pas, faites-le dès que possible."],
      ["Ne la manipulez pas", "Ne la grattez pas, ne la percez pas et n'essayez pas de l'enlever vous-même."],
      ["Gardez une trace de la lésion", "Prenez une photo nette et bien éclairée, avec une règle ou une pièce de monnaie à côté, et notez la date. Cela aide le médecin à repérer une évolution."],
      ["Préparez la consultation", "Notez depuis quand la lésion existe, si elle a changé, vos antécédents personnels ou familiaux de cancer de la peau et vos coups de soleil importants."],
      ["Laissez le médecin décider des examens", "Seul un médecin peut poser un diagnostic : il examinera la lésion avec un dermatoscope et décidera si une biopsie est nécessaire."],
    ],
  },
  mid: {
    icon: "!", title: "Signal intermédiaire",
    lead: "Le score se situe entre les deux seuils du modèle : il dépasse l'un d'eux mais pas l'autre.",
    interp: [
      "Le modèle est ici moins tranché. Ce résultat n'indique pas de maladie, mais il ne permet pas non plus d'écarter une lésion à surveiller.",
      "Dans ce cas, c'est l'avis d'un professionnel qui compte, plus que le score.",
    ],
    actions: [
      ["Programmez une consultation", "Parlez de cette lésion à votre médecin traitant ou à un dermatologue : il pourra l'examiner et, si besoin, vous orienter."],
      ["Surveillez la lésion", "Photographiez-la et comparez régulièrement, par exemple lors de votre auto-examen mensuel."],
      ["Appliquez la règle ABCDE", "Asymétrie, bords, couleur, diamètre, évolution : notez chaque point qui vous paraît inquiétant."],
      ["Consultez plus tôt en cas de changement", "Taille, forme, couleur, relief, démangeaison, saignement ou croûte : n'attendez pas votre prochain rendez-vous."],
    ],
  },
  low: {
    icon: "i", title: "Pas de signal d'alerte retenu par le modèle",
    lead: "Le score est sous les deux seuils du modèle pour cette image.",
    interp: [
      "Ce n'est pas une garantie : un résultat « faible » n'exclut pas une lésion à risque. Le modèle peut se tromper, notamment sur des images différentes de celles de son entraînement.",
      "Ce résultat ne doit jamais retarder une consultation si une lésion vous inquiète.",
    ],
    actions: [
      ["Gardez l'auto-examen mensuel", "Examinez toute votre peau une fois par mois, y compris les zones difficiles à voir (dos, cuir chevelu, plantes des pieds), avec un miroir ou l'aide d'un proche."],
      ["Utilisez la règle ABCDE et le « vilain petit canard »", "Repérez une lésion qui change, ou qui ne ressemble à aucune autre de votre peau."],
      ["Consultez en cas de doute", "Même si le modèle ne signale rien, un changement ou une inquiétude justifient l'avis d'un professionnel."],
      ["Protégez votre peau du soleil", "Écran à large spectre, indice 30 ou plus, vêtements couvrants, chapeau et lunettes."],
      ["Faites-vous suivre si vous avez des facteurs de risque", "Nombreux grains de beauté, antécédents familiaux ou personnels, système immunitaire affaibli : un examen annuel par un dermatologue est généralement conseillé."],
    ],
  },
};

/* ---------- Sélection du fichier ---------- */
const input = $("file"), drop = $("drop"), btn = $("go"), msg = $("msg");

function say(text, isErr) { msg.textContent = text; msg.className = "msg" + (isErr ? " err" : ""); }

function setFile(f) {
  if (!f) return;
  if (!/^image\/(jpeg|png)$/.test(f.type)) { say("Choisissez une image JPEG ou PNG.", true); return; }
  if (f.size > MAX_BYTES) { say("Image trop volumineuse (10 Mo maximum).", true); return; }
  current = f;
  say("");
  const url = URL.createObjectURL(f);
  const img = $("orig");
  img.onload = () => {
    $("fmeta").textContent = img.naturalWidth + " × " + img.naturalHeight + " px · " + (f.size / 1024).toFixed(0) + " Ko";
  };
  img.src = url;
  $("orig2").src = url;
  $("fname").textContent = f.name;
  $("picked").hidden = false;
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

/* ---------- Affichage du rapport ---------- */
function render(d) {
  const lowT = Math.min(d.threshold_standard, d.threshold_screening);
  const highT = Math.max(d.threshold_standard, d.threshold_screening);
  const level = d.probability < lowT ? "low" : d.probability < highT ? "mid" : "high";
  const L = LEVELS[level];

  $("banner").className = "banner card " + level;
  $("lvl-icon").textContent = L.icon;
  $("lvl-title").textContent = L.title;
  $("lvl-lead").textContent = L.lead;

  $("score").textContent = nf(d.probability);
  const pc = (x) => Math.max(0, Math.min(100, x * 100));
  const zl = $("z-low"), zm = $("z-mid"), zh = $("z-high");
  zl.style.width = pc(lowT) + "%";
  zm.style.left = pc(lowT) + "%"; zm.style.width = (pc(highT) - pc(lowT)) + "%";
  zh.style.left = pc(highT) + "%"; zh.style.right = "0";
  $("mk-low").style.left = pc(lowT) + "%";
  $("mk-high").style.left = pc(highT) + "%";
  $("marker").style.left = pc(d.probability) + "%";
  $("thr-note").textContent = "Seuil de dépistage : " + nf(d.threshold_screening) +
    " · Seuil standard : " + nf(d.threshold_standard) + ".";

  $("cam").src = "data:image/png;base64," + d.gradcam_png_base64;

  const interp = $("interp");
  interp.replaceChildren(...L.interp.map((t) => el("p", "", t)));
  const st = statsSentence();
  if (st) interp.appendChild(el("p", "small muted", st));

  $("actions").replaceChildren(...L.actions.map(([t, s]) => {
    const li = el("li");
    li.append(el("b", "", t), el("span", "", s));
    return li;
  }));

  const limits = [
    "Modèle expérimental, entraîné sur environ 2 900 images dermoscopiques du jeu public ISIC 2020, et évalué sur un petit jeu de test : ses résultats sont incertains.",
    "Jamais validé sur de vrais patients ni en conditions cliniques, ni sur des photos de téléphone.",
    "Les jeux de données dermatologiques publics représentent mal les peaux foncées : le modèle peut y être moins fiable.",
    "Il analyse une seule image, sans tenir compte de votre âge, de vos antécédents, de l'évolution de la lésion ni de son aspect à l'examen clinique.",
  ];
  if (typeof modelInfo.test_auc === "number") {
    limits.unshift("Performance mesurée sur le jeu de test : AUC = " + nf(modelInfo.test_auc) + " (1,00 serait parfait, 0,50 équivaut au hasard).");
  }
  $("limits").replaceChildren(...limits.map((t) => el("li", "", t)));

  $("commit").textContent = d.model_commit;
  $("stamp").textContent = "Rapport généré le " + new Date().toLocaleString("fr-FR") + " · modèle " + d.model_commit;
  $("empty").hidden = true;
  $("report").hidden = false;
  $("report").scrollIntoView({ behavior: "smooth", block: "start" });
}

btn.addEventListener("click", async () => {
  if (!current) return;
  btn.disabled = true;
  say("Analyse en cours…");
  const fd = new FormData();
  fd.append("file", current);
  try {
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || "erreur " + r.status);
    }
    render(await r.json());
    say("");
  } catch (e) {
    say("L'analyse a échoué : " + e.message, true);
  } finally {
    btn.disabled = false;
  }
});

$("print").addEventListener("click", () => window.print());

fetch("/api/model-info").then((r) => r.json()).then((m) => {
  modelInfo = m;
  $("commit").textContent = m.git_commit || "–";
  if (typeof m.val_auc === "number" && typeof m.test_auc === "number") {
    $("info").textContent = "AUC validation " + nf(m.val_auc) + " · AUC test " + nf(m.test_auc);
  }
}).catch(() => {});
