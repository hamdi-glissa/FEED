import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from backend.contract import Action, ModuleName as M, Problem, ProblemType as P, Profile
from backend.orchestrator import decision as dec
from backend.orchestrator import perception
from backend.orchestrator.classifier import DecisionClassifier, sklearn_supports_nan

# Les tests qui entraînent un arbre avec des NaN exigent scikit-learn >= 1.4
needs_nan = pytest.mark.skipif(not sklearn_supports_nan(), reason="scikit-learn >= 1.4 requis")


def csv_profile(ratio=0.1, missing=0.0, problems=(P.CLASS_IMBALANCE,), **over) -> Profile:
    ind = {"n_rows": 1000, "n_rows_analyzed": 1000, "n_columns": 6, "encoding": "utf-8-sig",
           "missing_rate_per_column": {"a": missing}, "missing_rate_total": missing,
           "n_exact_duplicates": 0, "n_approx_duplicates": 0, "has_labels": True,
           "class_balance": {"counts": {"x": 900, "y": 100}, "ratio": ratio, "is_imbalanced": ratio < 0.3},
           "is_small": False, "parsing_notes": {"columns_with_unit_or_percent": [],
                                                "columns_with_spelling_variants": []}}
    ind.update(over)
    return Profile(dataset_id="t", data_version=1, indicators=ind,
                   problems=[Problem(type=t, count=1) for t in problems])


def toy_classifier(min_confidence=0.6, flip=False) -> DecisionClassifier:
    """Arbre jouet : class_ratio < 0.3 -> labeling, sinon ready ; manquants >= 1 % -> cleaning."""
    rng = np.random.default_rng(0)
    names = perception.FEATURE_NAMES
    X = np.full((600, len(names)), np.nan)
    X[:, names.index("class_ratio")] = rng.uniform(0.02, 1, 600)
    X[:, names.index("missing_rate_total")] = rng.choice([0.0, 0.0, 0.05], 600)
    r, m = X[:, names.index("class_ratio")], X[:, names.index("missing_rate_total")]
    y = np.where(m >= 0.01, "cleaning", np.where(r < 0.3, "labeling", "ready"))
    if flip:
        y = np.where(y == "labeling", "ready", y)           # un classifieur qui écarte toujours
    model = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    return DecisionClassifier(model, names, "tree", min_confidence)


def test_rules_trace_names_the_rule_and_the_profile():
    d = dec.decide(M.MINING, csv_profile(missing=0.05, problems=(P.MISSING_VALUES,)))
    t = " | ".join(d.trace)
    assert "module choisi" in d.trace[0] and "profil lu : missing_values" in t
    assert "R1_donnees_sales" in t and d.trace[-1] == "décision finale : redirect « cleaning »"


@needs_nan
def test_tree_path_is_translated_into_sentences():
    clf = toy_classifier()
    d = dec.decide(M.MINING, csv_profile(ratio=0.1), classifier=clf)
    t = d.trace
    assert d.action == Action.SUGGEST and "R2_desequilibre_avant_fouille" in " ".join(t)
    assert any("classifieur (tree) : besoin = labeling" in line for line in t)
    assert any("ratio classe minoritaire / majoritaire = 0.1 ≤" in line for line in t)
    assert "le classifieur confirme la suggestion" in t
    assert t[-1] == "décision finale : suggest « labeling »"


@needs_nan
def test_missing_indicator_is_reported_in_the_path():
    clf = toy_classifier()
    prof = csv_profile(ratio=0.1)
    prof.indicators.pop("missing_rate_total")                 # indicateur absent -> NaN
    lines = clf.predict(prof).trace
    assert "taux global de valeurs manquantes : indicateur indisponible" in lines


@needs_nan
def test_classifier_can_veto_a_suggestion():
    clf = toy_classifier(flip=True)
    d = dec.decide(M.MINING, csv_profile(ratio=0.1), classifier=clf)
    assert d.action == Action.LAUNCH and d.target_module == M.MINING
    assert any("juge la suggestion inutile" in line for line in d.trace)
    assert dec.is_valid(d, M.MINING, csv_profile(ratio=0.1))


@needs_nan
def test_classifier_never_lifts_a_blocking_rule():
    clf = toy_classifier(flip=True)                           # dirait « ready »
    prof = csv_profile(ratio=0.5, missing=0.0, problems=(P.MISSING_VALUES,))
    d = dec.decide(M.MINING, prof, classifier=clf)
    assert d.action == Action.REDIRECT and d.target_module == M.CLEANING
    assert any("règle bloquante ne peut pas être levée" in line for line in d.trace)


@needs_nan
def test_low_confidence_falls_back_to_rules():
    clf = toy_classifier(flip=True, min_confidence=1.01)      # jamais assez sûr
    d = dec.decide(M.MINING, csv_profile(ratio=0.1), classifier=clf)
    assert d.action == Action.SUGGEST
    assert any("les règles décident" in line for line in d.trace)


@needs_nan
def test_images_are_left_to_the_rules():
    img = Profile(dataset_id="i", data_version=1, indicators={"n_images": 20},
                  problems=[Problem(type=P.BLUR, count=3)])
    d = dec.decide(M.LABELING, img, classifier=toy_classifier())
    assert d.action == Action.REDIRECT
    assert any("non applicable" in line for line in d.trace)


def test_no_classifier_trace_equals_rules_trace_plus_conclusion():
    prof = csv_profile()
    a, b = dec.decide(M.MINING, prof), dec.decide_rules(M.MINING, prof)
    assert a.action == b.action and a.trace[:-1] == b.trace and a.trace[-1].startswith("décision finale")


@needs_nan
def test_save_load_roundtrip_and_fallbacks(tmp_path):
    clf = toy_classifier()
    path = clf.save(tmp_path / "m.joblib")
    loaded = DecisionClassifier.load(path)
    assert loaded is not None and loaded.kind == "tree"
    assert loaded.predict(csv_profile(ratio=0.1)).label == "labeling"
    assert DecisionClassifier.load(tmp_path / "absent.joblib") is None
    (tmp_path / "bad.joblib").write_bytes(b"pas un modele")
    assert DecisionClassifier.load(tmp_path / "bad.joblib") is None
    old = DecisionClassifier(clf.model, ["autre"], "tree")
    assert DecisionClassifier.load(old.save(tmp_path / "old.joblib")) is None   # features périmées


@needs_nan
def test_forest_trace_gives_votes_and_top_features():
    from sklearn.ensemble import RandomForestClassifier
    names = perception.FEATURE_NAMES
    rng = np.random.default_rng(1)
    X = np.where(rng.random((300, len(names))) < 0.3, np.nan, rng.random((300, len(names))))
    y = rng.choice(["cleaning", "labeling", "ready"], 300)
    clf = DecisionClassifier(RandomForestClassifier(20, random_state=0).fit(X, y), names, "forest", 0.0)
    lines = clf.predict(csv_profile()).trace
    assert lines[0].startswith("vote de 20 arbres") and len(lines) == 4


def test_old_sklearn_means_rules_decide(tmp_path, monkeypatch):
    import sklearn
    path = tmp_path / "m.joblib"
    path.write_bytes(b"peu importe")
    monkeypatch.setattr(sklearn, "__version__", "1.2.2")
    assert not sklearn_supports_nan()
    assert DecisionClassifier.load(path) is None