import json

import export_metrics as e


def test_flatten_keeps_scalars_and_nested():
    flat = e.flatten({"a": 1, "b": {"c": 0.5, "d": [1, 2]}, "e": "x"})
    assert flat == {"a": 1, "b.c": 0.5, "e": "x"}


def test_main_writes_metrics(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"val_auc": 0.9, "test_auc": 0.88, "git_commit": "abc"}))
    out = tmp_path / "reports" / "metrics.json"
    e.main(["--model-dir", str(tmp_path), "--out", str(out)])
    assert json.loads(out.read_text())["test_auc"] == 0.88
