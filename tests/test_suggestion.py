"""Suggestion consultative : message, accepter, ignorer, parcours complets."""
import numpy as np
import pandas as pd
import pytest

from backend.contract import (
    Action, DatasetInfo, DatasetType, LabelingTask as T, ModuleName as M, Problem, ProblemType as P,
    Profile, Report,
)
from backend.orchestrator import decision as dec
from backend.orchestrator import messages as msg
from backend.orchestrator import orchestrator as orch
from backend.profiling import engine


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(orch, "CLASSIFIER", None)
    engine._MEMORY.clear()
    yield
    engine._MEMORY.clear()


def prof(*types) -> Profile:
    return Profile(dataset_id="t", data_version=1,
                   problems=[Problem(type=t, count=30, detail=f"d-{t.value}") for t in types])


def make_info(tmp_path, missing=0, ratio=0.5, rows=600) -> DatasetInfo:
    rng = np.random.default_rng(0)
    n_min = int(rows * ratio / (1 + ratio))
    df = pd.DataFrame({"id": range(rows), "x": rng.normal(size=rows).round(4)})
    df["label"] = ["a"] * (rows - n_min) + ["b"] * n_min
    df = df.astype(str)
    if missing:
        df.loc[: missing - 1, "x"] = "N/A"
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    return DatasetInfo(dataset_id="d", user_id="u", name="d.csv", type=DatasetType.CSV, path=str(path))


def rewrite(info, fn):
    df = pd.read_csv(info.path, dtype=str, keep_default_na=False)
    fn(df).to_csv(info.path, index=False)


def noop(module):
    return lambda info, ins: Report(dataset_id=info.dataset_id, module=module,
                                    data_version_after=info.data_version)


def step(o, info, chosen, decision):
    report = o.execute(info, decision)
    return report, o.on_report(info, chosen, report, decision)


# ---------------- Message ----------------
def test_suggestion_message_explains_and_offers_both_choices():
    text = msg.suggestion(M.MINING, M.LABELING, prof(P.CLASS_IMBALANCE).problems)
    assert "« Fouille »" in text and "« Étiquetage & Augmentation »" in text
    assert "(facultatif)" in text and "Pourquoi :" in text
    assert "d-class_imbalance" in text                       # le détail du profilage est repris
    assert "Accepter :" in text and "Ignorer :" in text


def test_suggestion_message_has_no_technical_identifier():
    text = msg.suggestion(M.MINING, M.LABELING, prof(P.CLASS_IMBALANCE, P.SMALL_DATASET).problems)
    for word in ("labeling", "mining", "cleaning", "analysis"):
        assert word not in text
    assert "peu stables" in text and "domine largement" in text


def test_decide_uses_the_new_suggestion_message():
    d = dec.decide(M.MINING, prof(P.CLASS_IMBALANCE))
    assert d.action == Action.SUGGEST and "Accepter :" in d.message and "Ignorer :" in d.message
    assert any("facultative" in line for line in d.trace)


# ---------------- Réponse de l'utilisateur ----------------
def test_accept_launches_the_suggested_module_with_the_suggested_instruction():
    s = dec.decide(M.MINING, prof(P.CLASS_IMBALANCE))
    info = DatasetInfo(dataset_id="d", user_id="u", name="d.csv", type=DatasetType.CSV, path="x")
    d = orch.Orchestrator().answer_suggestion(info, M.MINING, s, accept=True)
    assert d.action == Action.LAUNCH and d.target_module == M.LABELING
    assert d.instruction == s.instruction and d.instruction.labeling_task == T.BALANCE
    assert "Conseil accepté" in d.message
    assert "suggestion acceptée par l'utilisateur" in d.trace


def test_ignore_goes_to_the_chosen_module_without_asking_again(tmp_path):
    info = make_info(tmp_path, ratio=0.2, rows=1800)           # déséquilibre qui PERSISTE
    o = orch.Orchestrator()
    s = o.start(info, M.MINING)
    assert s.action == Action.SUGGEST
    d = o.answer_suggestion(info, M.MINING, s, accept=False)
    assert d.action == Action.LAUNCH and d.target_module == M.MINING
    assert "Conseil ignoré" in d.message and "suggestion ignorée par l'utilisateur" in d.trace


def test_answering_something_that_is_not_a_suggestion_is_refused():
    launch = dec.decide(M.MINING, prof())
    info = DatasetInfo(dataset_id="d", user_id="u", name="d.csv", type=DatasetType.CSV, path="x")
    with pytest.raises(orch.PipelineError):
        orch.Orchestrator().answer_suggestion(info, M.MINING, launch, accept=True)


# ---------------- Parcours complets ----------------
def test_full_flow_accept_then_back_to_the_chosen_module(tmp_path, monkeypatch):
    info = make_info(tmp_path, ratio=0.2, rows=1800)
    calls = []

    def balance(i, ins):
        calls.append(ins.labeling_task)
        rewrite(i, lambda d: pd.concat([d[d["label"] == "a"].iloc[:450], d[d["label"] == "b"]]))
        return Report(dataset_id=i.dataset_id, module=M.LABELING,
                      data_version_after=i.data_version + 1, actions_done=["équilibré"])

    monkeypatch.setitem(orch.MODULES, M.LABELING, balance)
    monkeypatch.setitem(orch.MODULES, M.MINING, noop(M.MINING))
    o = orch.Orchestrator()
    s = o.start(info, M.MINING)
    assert s.action == Action.SUGGEST
    d = o.answer_suggestion(info, M.MINING, s, accept=True)
    _, d2 = step(o, info, M.MINING, d)
    assert calls == [T.BALANCE]
    assert d2.action == Action.LAUNCH and d2.target_module == M.MINING
    assert "Retour à « Fouille »" in d2.message
    _, d3 = step(o, info, M.MINING, d2)
    assert d3.action == Action.FINISH


def test_full_flow_ignore_never_runs_the_suggested_module(tmp_path, monkeypatch):
    info = make_info(tmp_path, ratio=0.2, rows=1800)
    called = []
    monkeypatch.setitem(orch.MODULES, M.LABELING, lambda i, ins: called.append(1))
    monkeypatch.setitem(orch.MODULES, M.MINING, noop(M.MINING))
    o = orch.Orchestrator()
    s = o.start(info, M.MINING)
    d = o.answer_suggestion(info, M.MINING, s, accept=False)
    assert d.action == Action.LAUNCH and d.target_module == M.MINING
    _, d2 = step(o, info, M.MINING, d)
    assert d2.action == Action.FINISH and called == []


def test_suggestion_comes_after_the_mandatory_cleaning_and_can_still_be_ignored(tmp_path, monkeypatch):
    info = make_info(tmp_path, missing=30, ratio=0.2, rows=1800)

    def clean(i, ins):
        rewrite(i, lambda d: d[d["x"] != "N/A"])
        return Report(dataset_id=i.dataset_id, module=M.CLEANING,
                      data_version_after=i.data_version + 1, actions_done=["manquants"])

    monkeypatch.setitem(orch.MODULES, M.CLEANING, clean)
    monkeypatch.setitem(orch.MODULES, M.MINING, noop(M.MINING))
    o = orch.Orchestrator()
    d = o.start(info, M.MINING)
    assert d.action == Action.REDIRECT and d.target_module == M.CLEANING      # obligatoire d'abord
    _, s = step(o, info, M.MINING, d)
    assert s.action == Action.SUGGEST and "Accepter :" in s.message          # puis le conseil facultatif
    d2 = o.answer_suggestion(info, M.MINING, s, accept=False)
    assert d2.action == Action.LAUNCH and d2.target_module == M.MINING
    _, d3 = step(o, info, M.MINING, d2)
    assert d3.action == Action.FINISH