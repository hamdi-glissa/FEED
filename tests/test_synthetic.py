import sys

import numpy as np
import pandas as pd
import pytest

from backend.orchestrator import perception
from backend.training import synthetic as syn

DETECTED_AS = {"missing": "missing_values", "duplicates": "duplicates", "format": "format",
               "encoding": "encoding", "unlabeled": "unlabeled",
               "imbalance": "class_imbalance", "small": "small_dataset"}


@pytest.fixture(scope="module")
def rows():
    return syn.build_rows(n_bases=10, variants=3, families=["classif", "blobs"], seed=3)


def test_columns_and_sizes(rows):
    assert len(rows) == 30 and rows["group"].nunique() == 10
    assert set(perception.FEATURE_NAMES) <= set(rows.columns)
    assert set(rows["truth"]) <= {"cleaning", "labeling", "ready"}


def test_same_seed_same_data():
    a = syn.build_rows(2, 2, ["classif"], seed=11)
    b = syn.build_rows(2, 2, ["classif"], seed=11)
    pd.testing.assert_frame_equal(a, b)


def test_truth_follows_injected_defects_not_rules():
    inj = syn.Injection(family="x", group=0, mode="t", n_rows=1000)
    assert inj.truth() == "ready"
    inj.missing_rate = 0.002                       # négligeable : pas un défaut
    assert inj.truth() == "ready"
    inj.missing_rate = 0.05
    assert inj.truth() == "cleaning"
    inj.missing_rate, inj.class_ratio = 0.0, 0.1
    assert inj.truth() == "labeling"
    inj.latin1 = True                              # nettoyage prime sur étiquetage
    assert inj.truth() == "cleaning"


def test_every_injected_defect_is_seen_by_the_real_profiler(rows):
    """Contrôle du générateur : ce qu'on injecte laisse bien une trace dans le profilage.

    Exception connue : un fichier latin-1 peut être mal décodé par le profilage (ex. cp1256
    détecté sur un petit fichier), ce qui masque les AUTRES défauts de texte (variantes de
    casse). L'encodage, lui, reste détecté : le jeu est bien vu comme à nettoyer.
    """
    for defect, problem in DETECTED_AS.items():
        sub = rows[rows["defects"].str.contains(defect)]
        if defect != "encoding":
            sub = sub[~sub["defects"].str.contains("encoding")]
        assert sub["profile_problems"].str.contains(problem).all(), defect


def test_every_cleaning_label_leaves_a_visible_trace(rows):
    """Pas de bruit d'étiquette : un jeu étiqueté 'cleaning' a au moins un problème détecté."""
    cleaning = rows[rows["truth"] == "cleaning"]
    visible = ("missing_values", "duplicates", "format", "encoding")
    assert all(any(v in p for v in visible) for p in cleaning["profile_problems"])


def test_all_three_classes_and_scenarios_appear():
    df = syn.build_rows(30, 3, ["classif", "blobs"], seed=5)
    assert set(df["truth"]) == {"cleaning", "labeling", "ready"}
    assert {"propre", "simple", "multiple"} <= set(df["scenario"])


def test_clean_mode_without_defect_is_ready():
    rng = np.random.default_rng(0)
    clean = syn.make_clean_base("classif", rng)
    df, inj = syn.degrade(clean, "classif", 0, rng, mode="clean")
    assert inj.truth() == "ready" and not inj.cleaning_defects() and not inj.labeling_defects()


def test_test_only_families_are_not_training_families():
    assert {"iris", "wine", "breast_cancer", "moons"}.isdisjoint(syn.TRAIN_FAMILIES)


def test_cli_writes_csv(tmp_path, monkeypatch):
    out = tmp_path / "t.csv"
    monkeypatch.setattr(sys, "argv", ["synthetic", "--n-bases", "2", "--variants", "2",
                                      "--seed", "1", "--out", str(out)])
    syn.main()
    assert len(pd.read_csv(out)) == 4