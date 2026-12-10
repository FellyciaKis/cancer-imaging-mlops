import numpy as np

import drift_report as d
import make_reference as m


def test_psi_identical_is_small_and_shift_is_large():
    rng = np.random.default_rng(0)
    ref = rng.beta(2, 8, 500)
    same = rng.beta(2, 8, 500)
    shifted = rng.beta(6, 3, 500)
    assert d.psi(ref, same) < 0.1
    assert d.psi(ref, shifted) > 0.25


def test_ks_stat_bounds():
    a = np.linspace(0, 1, 100)
    assert d.ks_stat(a, a) == 0
    assert d.ks_stat(a, a + 5) == 1


def test_assess_statuses():
    rng = np.random.default_rng(1)
    ref = rng.beta(2, 8, 300).tolist()
    assert d.assess(ref, rng.beta(2, 8, 5).tolist())["status"] == "INSUFFISANT"
    assert d.assess(ref, rng.beta(2, 8, 300).tolist(), threshold=0.3)["status"] == "OK"
    out = d.assess(ref, rng.beta(7, 2, 300).tolist(), threshold=0.3)
    assert out["status"] == "ALERTE"
    assert out["rate_above_threshold_production"] > out["rate_above_threshold_reference"]


def test_html_report_is_escaped_and_rendered():
    summary = {"status": "OK", "message": "<b>x</b>", "psi": 0.01}
    page = d.build_html(summary, [0.1, 0.2, 0.3], [0.2, 0.25], {"2026-12-06": 2})
    assert "&lt;b&gt;" in page and "<svg" in page and "2026-12-06" in page


def test_auc():
    assert m.auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert m.auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert m.auc([0.5, 0.5], [1, 0]) == 0.5
    assert m.auc([0.5], [1]) is None


def test_find_upload_field_from_openapi():
    spec = {
        "paths": {"/predict": {"post": {"requestBody": {"content": {"multipart/form-data": {"schema": {"$ref": "#/components/schemas/Body_predict"}}}}}}},
        "components": {"schemas": {"Body_predict": {"properties": {"image": {"type": "string", "format": "binary"}}}}},
    }
    assert m.find_upload_field(spec) == "image"
    assert m.find_upload_field({}) == "file"
