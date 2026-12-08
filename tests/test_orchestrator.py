from backend.contract import Action, ModuleName, Problem, ProblemType, Profile
from backend.orchestrator.decision import decide


def _profile(*types: ProblemType) -> Profile:
    return Profile(dataset_id="t", data_version=1,
                   problems=[Problem(type=t, count=1) for t in types])


def test_dirty_data_blocks_mining():
    d = decide(ModuleName.MINING, _profile(ProblemType.MISSING_VALUES))
    assert d.action == Action.REDIRECT and d.target_module == ModuleName.CLEANING


def test_imbalance_before_mining_is_only_a_suggestion():
    p = _profile(ProblemType.CLASS_IMBALANCE)
    assert decide(ModuleName.MINING, p).action == Action.SUGGEST
    assert decide(ModuleName.MINING, p, ignore_suggestion=True).action == Action.LAUNCH


def test_analysis_accepts_raw_data():
    d = decide(ModuleName.ANALYSIS, _profile(ProblemType.MISSING_VALUES))
    assert d.action == Action.LAUNCH
