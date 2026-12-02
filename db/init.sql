CREATE TABLE patient (
    patient_id TEXT PRIMARY KEY,
    sex        TEXT
);

CREATE TABLE image (
    image_id   TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patient(patient_id),
    label      SMALLINT NOT NULL CHECK (label IN (0, 1)),  -- 0 bénin, 1 malin
    diagnosis  TEXT,
    age_approx INT,
    site       TEXT,
    path       TEXT NOT NULL,
    sha256     TEXT NOT NULL,
    split      TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    institution TEXT
);
CREATE INDEX idx_image_split ON image(split);
CREATE INDEX idx_image_patient ON image(patient_id);

CREATE TABLE modele (
    modele_id   SERIAL PRIMARY KEY,
    version     TEXT NOT NULL,
    commit_git  TEXT,
    auc_val     REAL,
    sensibilite REAL,
    date_entrainement TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE prediction (
    prediction_id SERIAL PRIMARY KEY,
    modele_id     INT REFERENCES modele(modele_id),
    image_sha256  TEXT,
    proba_maligne REAL NOT NULL,
    date_pred     TIMESTAMPTZ DEFAULT now()
);
