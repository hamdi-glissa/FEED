"""Suivi de l'état du pipeline par (utilisateur, jeu de données)."""
import numpy as np
import pandas as pd
import pytest

from backend.contract import (
    Action, DatasetInfo, DatasetType, ModuleName as M, Phase, Report,
)
from backend.orchestrator import orchestrator as orch
from backend.orchestrator.orchestrator import Orchestrator, PipelineError
from backend.orchestrator.state import InMemoryStateStore, JsonStateStore
from backend.profiling import engine


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(orch, "CLASSIFIER", None)
    engine._MEMORY.clear()
    yield
    engine._MEMORY.clear()


def make_info(tmp_path, missing=0, ratio=1.0, rows=600, user="u", ds="d") -> DatasetInfo:
    rng = np.random.default_rng(0)
    n_min = int(rows * ratio / (1 + ratio))
    df = pd.DataFrame({"id": range(rows), "x": rng.normal(size=rows).round(4)})
    df["label"] = ["a"] * (rows - n_min) + ["b"] * n_min
    df = df.astype(str)
    if missing:
        df.loc[: missing - 1, "x"] = "N/A"
    path = tmp_path / f"{user}_{ds}.csv"
    df.to_csv(path, index=False)
    return DatasetInfo(dataset_id=ds, user_id=user, name="d.csv", type=DatasetType.CSV, path=str(path))


def fixer(count=None):
    """Faux Nettoyage : remplace les « N/A » (tous, ou les `count` premiers)."""
    def run(info, ins):
        df = pd.read_csv(info.path, dtype=str, keep_default_na=False)
        idx = df.index[df["x"] == "N/A"]
        if count is not None:
            idx = idx[:count]
        df.loc[idx, "x"] = "1.0"
        df.to_csv(info.path, index=False)
        return Report(dataset_id=info.dataset_id, module=M.CLEANING, data_version_after=info.data_version + 1)
    return run


def noop(module):
    return lambda info, ins: Report(dataset_id=info.dataset_id, module=module,
                                    data_version_after=info.data_version)


def test_start_saves_state(tmp_path):
    o, info = Orchestrator(), make_info(tmp_path, missing=30)
    d = o.start(info, M.MINING)
    s = o.get_state(info)
    assert d.action == Action.REDIRECT and s.phase == Phase.READY_TO_RUN
    assert s.chosen_module == M.MINING and s.pending.target_module == M.CLEANING
    assert len(s.decisions) == 1


def test_no_state_before_start(tmp_path):
    assert Orchestrator().get_state(make_info(tmp_path)) is None


def test_states_isolated_by_user(tmp_path):
    o = Orchestrator()
    a, b = make_info(tmp_path, user="alice"), make_info(tmp_path, user="bob")
    o.start(a, M.CLEANING)
    assert o.get_state(a) is not None and o.get_state(b) is None


def test_states_isolated_by_dataset(tmp_path):
    o = Orchestrator()
    a, b = make_info(tmp_path, ds="d1"), make_info(tmp_path, ds="d2")
    o.start(a, M.CLEANING)
    o.start(b, M.ANALYSIS)
    assert o.get_state(a).chosen_module == M.CLEANING
    assert o.get_state(b).chosen_module == M.ANALYSIS


def test_execute_without_start_raises(tmp_path):
    with pytest.raises(PipelineError):
        Orchestrator().execute(make_info(tmp_path))


def test_state_driven_flow(tmp_path, monkeypatch):
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fixer())
    o, info = Orchestrator(), make_info(tmp_path, missing=30)
    o.start(info, M.MINING)
    o.execute(info)
    s = o.get_state(info)
    assert s.phase == Phase.AWAITING_VALIDATION and s.last_report is not None
    d = o.continue_(info)
    s = o.get_state(info)
    assert d.action == Action.LAUNCH and d.target_module == M.MINING
    assert len(s.steps) == 1 and s.steps[0].role == "required" and s.steps[0].progress is True
    assert s.phase == Phase.READY_TO_RUN


def test_on_report_wrong_phase_raises(tmp_path):
    o, info = Orchestrator(), make_info(tmp_path, missing=30)
    o.start(info, M.MINING)
    with pytest.raises(PipelineError):
        o.on_report(info)


def test_iterations_counted(tmp_path, monkeypatch):
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fixer(count=10))
    o, info = Orchestrator(), make_info(tmp_path, missing=30)
    o.start(info, M.CLEANING)
    o.execute(info)
    assert o.get_state(info).iterations == {"cleaning": 1}


def test_iteration_cap_stops(tmp_path, monkeypatch):
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fixer(count=10))
    o, info = Orchestrator(max_iterations=1), make_info(tmp_path, missing=30)
    o.start(info, M.CLEANING)
    o.execute(info)
    d = o.continue_(info)
    assert d.action == Action.STOP and o.get_state(info).phase == Phase.STOPPED


def test_declined_suggestion_is_remembered(tmp_path):
    o, info = Orchestrator(), make_info(tmp_path, ratio=0.1)
    s = o.start(info, M.MINING)
    assert s.action == Action.SUGGEST and o.get_state(info).phase == Phase.AWAITING_SUGGESTION
    d = o.answer_suggestion(info, accept=False)
    st = o.get_state(info)
    assert M.LABELING in st.declined_suggestions
    assert d.action == Action.LAUNCH and d.target_module == M.MINING


def test_accepted_suggestion_without_progress_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setitem(orch.MODULES, M.LABELING, noop(M.LABELING))
    o, info = Orchestrator(), make_info(tmp_path, ratio=0.1)
    o.start(info, M.MINING)
    d = o.answer_suggestion(info, accept=True)
    assert d.action == Action.LAUNCH and d.target_module == M.LABELING
    assert o.get_state(info).consultative_module == M.LABELING
    o.execute(info)
    nxt = o.continue_(info)
    st = o.get_state(info)
    assert nxt.action == Action.LAUNCH and nxt.target_module == M.MINING
    assert M.LABELING in st.declined_suggestions and st.steps[-1].role == "suggested"


def test_answer_suggestion_errors(tmp_path):
    o, info = Orchestrator(), make_info(tmp_path, ratio=0.1)
    with pytest.raises(PipelineError):
        o.answer_suggestion(info, accept=True)      # rien en attente
    o.start(info, M.MINING)
    with pytest.raises(PipelineError):
        o.answer_suggestion(info)                   # accept manquant


def test_json_store_survives_restart(tmp_path):
    store_dir = tmp_path / "pipe"
    info = make_info(tmp_path, missing=30)
    Orchestrator(JsonStateStore(store_dir)).start(info, M.MINING)
    s = Orchestrator(JsonStateStore(store_dir)).get_state(info)
    assert s is not None and s.phase == Phase.READY_TO_RUN and s.chosen_module == M.MINING


def test_json_store_filename_is_safe(tmp_path):
    store = JsonStateStore(tmp_path / "pipe")
    from backend.contract import PipelineState
    store.save(PipelineState(user_id="../evil", dataset_id="a/b"))
    assert all(p.parent == tmp_path / "pipe" for p in (tmp_path / "pipe").glob("*.json"))
    assert store.get("../evil", "a/b") is not None
    store.delete("../evil", "a/b")
    assert store.get("../evil", "a/b") is None


def test_reset_deletes_state(tmp_path):
    o, info = Orchestrator(InMemoryStateStore()), make_info(tmp_path)
    o.start(info, M.CLEANING)
    o.reset(info)
    assert o.get_state(info) is None


def test_finish_and_crash(tmp_path, monkeypatch):
    monkeypatch.setitem(orch.MODULES, M.CLEANING, fixer())
    o, info = Orchestrator(), make_info(tmp_path, missing=30)
    o.start(info, M.CLEANING)
    o.execute(info)
    assert o.continue_(info).action == Action.FINISH
    assert o.get_state(info).phase == Phase.FINISHED

    def boom(i, ins):
        raise RuntimeError("x")
    monkeypatch.setitem(orch.MODULES, M.CLEANING, boom)
    info2 = make_info(tmp_path, missing=30, ds="d2")
    o.start(info2, M.CLEANING)
    o.execute(info2)
    assert o.continue_(info2).action == Action.STOP
    assert o.get_state(info2).phase == Phase.STOPPED