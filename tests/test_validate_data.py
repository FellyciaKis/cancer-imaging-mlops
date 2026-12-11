import validate_data as v


def make_rows(n_patients=40, per_patient=3):
    """Jeu cohérent : split par patient (≈70/15/15), 20 % de malins dans chaque split."""
    rows, i = [], 0
    for p in range(n_patients):
        split = "train" if p < 28 else ("val" if p < 34 else "test")
        for k in range(per_patient):
            i += 1
            rows.append(
                {
                    "image_id": i,
                    "patient_id": f"P{p}",
                    "label": 1 if (p % 5 == 0) else 0,
                    "split": split,
                    "sha256": f"h{i}",
                    "path": f"data/processed/{i}.jpg",
                    "age_approx": 40 + (p % 30),
                    "institution": "A",
                }
            )
    return rows


def check(rows, **kw):
    kw.setdefault("min_images", 10)
    return v.run_checks(rows, **kw)


def test_clean_dataset_passes():
    metrics, details = check(make_rows(), file_exists=lambda p: True)
    assert metrics["passed"], details["errors"]
    assert metrics["n_patients"] == 40


def test_patient_leak_is_error():
    rows = make_rows()
    rows[0]["split"] = "test"  # patient P0 apparaît dans train et test
    metrics, details = check(rows)
    assert not metrics["passed"]
    assert any("plusieurs splits" in e for e in details["errors"])


def test_duplicate_image_across_splits_is_error():
    rows = make_rows()
    rows[0]["sha256"] = rows[-1]["sha256"]
    _, details = check(rows)
    assert any("dupliquée" in e for e in details["errors"])


def test_invalid_label_and_unknown_split():
    rows = make_rows()
    rows[1]["label"] = 2
    rows[2]["split"] = "valid"
    _, details = check(rows)
    text = " ".join(details["errors"])
    assert "0/1" in text and "splits inattendus" in text


def test_single_class_split_is_error():
    rows = make_rows()
    for r in rows:
        if r["split"] == "val":
            r["label"] = 0
    _, details = check(rows)
    assert any("une seule classe" in e for e in details["errors"])


def test_missing_files_are_error():
    metrics, details = check(make_rows(), file_exists=lambda p: False)
    assert metrics["n_missing_files"] == 120
    assert any("introuvable" in e for e in details["errors"])


def test_too_few_images_and_empty():
    metrics, _ = v.run_checks([], min_images=100)
    assert not metrics["passed"]


def test_proportions_only_warn():
    rows = [r for r in make_rows() if r["split"] != "test" or r["patient_id"] in ("P34", "P35")]
    metrics, details = check(rows)
    assert metrics["passed"], details["errors"]
    assert details["warnings"]
