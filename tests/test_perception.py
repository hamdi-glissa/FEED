import math

from backend.contract import ModuleName, Problem, ProblemType, Profile
from backend.orchestrator import perception as pc


def _csv_profile(**over) -> Profile:
    ind = {
        "n_rows": 1000, "n_rows_analyzed": 1000, "n_columns": 8, "encoding": "utf-8-sig",
        "missing_rate_per_column": {"a": 0.0, "b": 0.12}, "missing_rate_total": 0.015,
        "n_exact_duplicates": 20, "n_approx_duplicates": 10, "label_column": "label",
        "has_labels": True,
        "class_balance": {"counts": {"x": 800, "y": 200}, "ratio": 0.25, "is_imbalanced": True},
        "is_small": False,
        "parsing_notes": {"columns_with_unit_or_percent": ["p"], "columns_with_spelling_variants": ["v", "p"]},
    }
    ind.update(over)
    return Profile(dataset_id="t", data_version=1, indicators=ind, problems=[
        Problem(type=ProblemType.MISSING_VALUES, count=120),
        Problem(type=ProblemType.CLASS_IMBALANCE, count=200),
    ])


def test_perceive_csv_reads_indicators():
    p = pc.perceive(_csv_profile())
    assert p.kind == "csv" and p.n_items == 1000 and p.n_columns == 8
    assert p.missing_rate == 0.015 and p.max_column_missing_rate == 0.12
    assert math.isclose(p.exact_dup_rate, 0.02) and math.isclose(p.approx_dup_rate, 0.01)
    assert p.encoding_ok is True and p.n_format_columns == 2
    assert p.has_labels is True and p.class_ratio == 0.25 and p.n_classes == 2
    assert p.is_dirty and len(p.cleaning_problems) == 1 and len(p.labeling_problems) == 1


def test_missing_model_indicators_are_tolerated():
    p = pc.perceive(_csv_profile())
    assert p.anomaly_rate is None and p.missing_indicators == ["anomaly_rate"]
    feats = pc.extract_features(_csv_profile())
    assert math.isnan(feats["anomaly_rate"])
    assert list(feats) == pc.FEATURE_NAMES


def test_model_indicators_are_read_under_any_known_name():
    p = pc.perceive(_csv_profile(anomalies_rate=0.04))
    assert p.anomaly_rate == 0.04 and p.missing_indicators == []
    img = Profile(dataset_id="i", data_version=1,
                  indicators={"n_images": 50, "blurry_rate": 0.2, "noise_rate": "n/a"})
    q = pc.perceive(img)
    assert q.kind == "images" and q.blur_rate == 0.2
    assert q.noise_rate is None and q.missing_indicators == ["noise_rate"]


def test_empty_or_odd_profiles_do_not_crash():
    for ind in ({}, {"n_rows": 0}, {"n_rows": 10, "class_balance": None, "missing_rate_per_column": {}}):
        prof = Profile(dataset_id="e", data_version=1, indicators=ind)
        p = pc.perceive(prof)
        assert not p.is_dirty
        feats = pc.extract_features(prof)
        assert feats is None or list(feats) == pc.FEATURE_NAMES


def test_images_have_no_classifier_features():
    img = Profile(dataset_id="i", data_version=1, indicators={"n_images": 10})
    assert pc.extract_features(img) is None


def test_problems_and_progress_helpers():
    prof = _csv_profile()
    assert [x.type for x in pc.problems_for(prof, ModuleName.CLEANING)] == [ProblemType.MISSING_VALUES]
    assert pc.has_problem(prof, ProblemType.CLASS_IMBALANCE)
    b = [Problem(type=ProblemType.MISSING_VALUES, count=10)]
    assert pc.made_progress(b, [Problem(type=ProblemType.MISSING_VALUES, count=4)])
    assert pc.made_progress(b, [])
    assert not pc.made_progress(b, b)