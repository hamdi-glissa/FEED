"""Scénarios de bout en bout : vrais CSV, VRAI re-profilage, modules factices."""
import numpy as np
import pandas as pd
import pytest

from backend.contract import (
    Action, DatasetInfo, DatasetType, ModuleName as M, ProblemType as P, Report, ReportStatus,
)
from backend.orchestrator import orchestrator as orch
from backend.profiling import engine


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(orch, "CLASSIFIER", None)                 # les règles décident
    engine._MEMORY.clear()
    yield
    engine._MEMORY.clear()


def make_info(tmp_path, missing=0, dups=0, ratio=0.5, labeled=True, rows=600) -> DatasetInfo:
    rng = np.random.default_rng(0)
    n_min = int(rows * ratio / (1 + ratio))
    df = pd.DataFrame({"id": range(rows), "x": rng.normal(size=rows).round(4)})
    if labeled:
        df["label"] = ["a"] * (rows - n_min) + ["b"] * n_min
    df = df.astype(str)
    if missing:
        df.loc[: missing - 1, "x"] = "N/A"
    if dups:
        df = pd.concat([df, df.iloc[-dups:]], ignore_index=True)
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    return DatasetInfo(dataset_id="d", user_id="u", name="d.csv", type=DatasetType.CSV, path=str(path))


def rewrite(info, fn):
    df = pd.read_csv(info.path, dtype=str, keep_default_na=False)
    fn(df).to_csv(info.path, index=False)


def fake_cleaning(fix_missing=True, fix_dups=True, bump=True):
    def run(info, instruction):
        wanted = {p.type for p in instruction.problems_to_fix}
        done = []
        if fix_missing and P.MISSING_VALUES in wanted:
            rewrite(info, lambda d: d[d["x"] != "N/A"]); done.append("missing")
        if fix_dups and P.DUPLICATES in wanted:
            rewrite(info, lambda d: d.drop_duplicates()); done.append("dups")
        return Report(dataset_id=info.dataset_id, module=M.CLEANING,
                      data_version_after=info.data_version + (1 if bump and done else 0), actions_done=done)
    return run


def noop(module):
    return lambda info, ins: Report(dataset_id=info.dataset_id, module=module,
                                    data_version_after=info.data_version)


def step(o, info, chosen, decision):
    """execute + on_report : renvoie (rapport, nouvelle décision)."""
    report = o.execute(info, decision)
    return report, o.on_report(info, chosen, report, decision)


def test_nominal_dirty_data_cleaned_then_back_to_the_chosen_module(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30)
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fake_cleaning())
    monkeypatch.setitem(orch.MODULES, M.MINING, noop(M.MINING))
    o = orch.Orchestrator()
    d = o.start(info, M.MINING)
    assert d.action == Action.REDIRECT and "Parcours : Nettoyage → Fouille" in d.message
    _, d2 = step(o, info, M.MINING, d)
    assert d2.action == Action.LAUNCH and d2.target_module == M.MINING          # retour au module souhaité
    assert "Retour à « Fouille »" in d2.message and info.data_version == 2
    assert any("re-profilage" in t for t in d2.trace) and d2.trace[-1] == "décision finale : launch « mining »"
    _, d3 = step(o, info, M.MINING, d2)
    assert d3.action == Action.FINISH and "résultats" in d3.message


def test_partial_cleaning_relaunches_with_only_what_remains(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30, dups=20)
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fake_cleaning(fix_dups=False))
    o = orch.Orchestrator()
    d = o.start(info, M.MINING)
    assert {p.type for p in d.instruction.problems_to_fix} == {P.MISSING_VALUES, P.DUPLICATES}
    _, d2 = step(o, info, M.MINING, d)                      # consigne partielle : seuls les manquants corrigés
    assert d2.action == Action.REDIRECT
    assert [p.type for p in d2.instruction.problems_to_fix] == [P.DUPLICATES]
    assert "Il reste des points à traiter" in d2.message
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fake_cleaning())
    _, d3 = step(o, info, M.MINING, d2)
    assert d3.action == Action.LAUNCH and d3.target_module == M.MINING


def test_module_without_effect_stops_instead_of_looping(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30)                    # le stub actuel ne corrige rien
    monkeypatch.setitem(orch.MODULES, M.CLEANING, noop(M.CLEANING))
    o = orch.Orchestrator()
    d = o.start(info, M.LABELING)
    _, d2 = step(o, info, M.LABELING, d)
    assert d2.action == Action.STOP and "n'a pas amélioré" in d2.message
    assert "Valeurs manquantes" in d2.message


def test_lying_report_is_not_believed(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30)
    monkeypatch.setitem(orch.MODULES, M.CLEANING, lambda i, ins: Report(
        dataset_id=i.dataset_id, module=M.CLEANING, data_version_after=i.data_version + 1,
        actions_done=["tout nettoyé"], summary="parfait"))
    o = orch.Orchestrator()
    d = o.start(info, M.MINING)
    _, d2 = step(o, info, M.MINING, d)
    assert d2.action == Action.STOP


def test_real_fix_without_version_bump_is_still_detected(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30)
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fake_cleaning(bump=False))
    o = orch.Orchestrator()
    d = o.start(info, M.MINING)
    _, d2 = step(o, info, M.MINING, d)                         # le fichier a changé : l'empreinte le révèle
    assert d2.action == Action.LAUNCH


def test_failed_or_crashing_module_stops(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30)
    monkeypatch.setitem(orch.MODULES, M.CLEANING, lambda i, ins: Report(
        dataset_id=i.dataset_id, module=M.CLEANING, status=ReportStatus.FAILED, summary="disque plein"))
    o = orch.Orchestrator()
    d = o.start(info, M.MINING)
    _, d2 = step(o, info, M.MINING, d)
    assert d2.action == Action.STOP and "disque plein" in d2.message and info.data_version == 1

    def boom(i, ins):
        raise RuntimeError("bug")
    monkeypatch.setitem(orch.MODULES, M.CLEANING, boom)
    report, d3 = step(o, info, M.MINING, d)
    assert report.status == ReportStatus.FAILED and "RuntimeError" in report.summary
    assert d3.action == Action.STOP


def test_chosen_cleaning_finishes_with_results(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30)
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fake_cleaning())
    o = orch.Orchestrator()
    d = o.start(info, M.CLEANING)
    assert d.action == Action.LAUNCH
    _, d2 = step(o, info, M.CLEANING, d)
    assert d2.action == Action.FINISH and "Corrigé : valeurs manquantes" in d2.message


def test_suggestion_accepted_and_applied_then_not_asked_again(tmp_path, monkeypatch):
    info = make_info(tmp_path, ratio=0.1)                       # propre mais déséquilibré
    def balance(i, ins):
        rewrite(i, lambda d: pd.concat([d[d["label"] == "a"].iloc[:90], d[d["label"] == "b"]]))
        return Report(dataset_id=i.dataset_id, module=M.LABELING, data_version_after=i.data_version + 1,
                      actions_done=["équilibré"])
    monkeypatch.setitem(orch.MODULES, M.LABELING, balance)
    o = orch.Orchestrator()
    s = o.start(info, M.MINING)
    assert s.action == Action.SUGGEST and s.instruction.labeling_task.value == "balance"
    _, d2 = step(o, info, M.MINING, s)                          # l'utilisateur accepte : on exécute la suggestion
    assert d2.action == Action.LAUNCH and d2.target_module == M.MINING


def test_failed_suggestion_does_not_block_the_chosen_module(tmp_path, monkeypatch):
    info = make_info(tmp_path, ratio=0.1)
    monkeypatch.setitem(orch.MODULES, M.LABELING, noop(M.LABELING))   # ne change rien
    o = orch.Orchestrator()
    s = o.start(info, M.MINING)
    assert s.action == Action.SUGGEST
    _, d2 = step(o, info, M.MINING, s)
    assert d2.action == Action.LAUNCH and d2.target_module == M.MINING     # conseil facultatif : on avance
    assert "facultatif" in d2.message                                      # et il n'est PAS redemandé


def test_labeling_both_tasks_partial_then_only_balance(tmp_path, monkeypatch):
    info = make_info(tmp_path, labeled=False, rows=300)          # sans étiquettes ET petit jeu -> BOTH
    def label_only(i, ins):
        rewrite(i, lambda d: d.assign(label=["a"] * 150 + ["b"] * 150))
        return Report(dataset_id=i.dataset_id, module=M.LABELING, data_version_after=i.data_version + 1,
                      actions_done=["étiqueté"])
    monkeypatch.setitem(orch.MODULES, M.LABELING, label_only)
    o = orch.Orchestrator()
    d = o.start(info, M.LABELING)
    assert d.instruction.labeling_task.value == "both"
    _, d2 = step(o, info, M.LABELING, d)
    assert d2.action == Action.LAUNCH and d2.instruction.labeling_task.value == "balance"


def test_mining_on_clean_balanced_data_goes_straight_to_results(tmp_path, monkeypatch):
    info = make_info(tmp_path)
    monkeypatch.setitem(orch.MODULES, M.MINING, noop(M.MINING))
    o = orch.Orchestrator()
    d = o.start(info, M.MINING)
    assert d.action == Action.LAUNCH
    _, d2 = step(o, info, M.MINING, d)
    assert d2.action == Action.FINISH