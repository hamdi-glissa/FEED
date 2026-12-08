import inspect

import pytest

from backend.contract import ModuleName as M, Problem, ProblemType as P, Profile
from backend.orchestrator import rules

CLEAN_PROBLEMS = [P.ENCODING, P.FORMAT, P.MISSING_VALUES, P.DUPLICATES, P.CONSTRAINT_VIOLATION,
                  P.ANOMALIES, P.CORRUPTED_FILES, P.LOW_RESOLUTION, P.NOISE, P.BLUR, P.NEAR_DUPLICATES]


def prof(*types) -> Profile:
    return Profile(dataset_id="t", data_version=1,
                   problems=[Problem(type=t, count=1) for t in types])


@pytest.mark.parametrize("problem", CLEAN_PROBLEMS)
@pytest.mark.parametrize("chosen", [M.LABELING, M.MINING])
def test_every_cleaning_problem_blocks_labeling_and_mining(problem, chosen):
    rule = rules.blocking_rule(chosen, prof(problem))
    assert rule is not None and rule.required == M.CLEANING and rule.kind == rules.BLOCKING
    assert rules.blocking_prerequisite(chosen, prof(problem)) == M.CLEANING


def test_analysis_and_cleaning_are_never_blocked():
    p = prof(P.MISSING_VALUES, P.DUPLICATES)
    assert rules.blocking_prerequisite(M.ANALYSIS, p) is None
    assert rules.blocking_prerequisite(M.CLEANING, p) is None


def test_clean_data_is_not_blocked():
    p = prof(P.CLASS_IMBALANCE, P.UNLABELED, P.SMALL_DATASET)  # problèmes du Module 3 : pas bloquants
    assert rules.blocking_prerequisite(M.LABELING, p) is None
    assert rules.blocking_prerequisite(M.MINING, p) is None


def test_blocking_wins_over_consultative():
    p = prof(P.MISSING_VALUES, P.CLASS_IMBALANCE)
    assert rules.blocking_prerequisite(M.MINING, p) == M.CLEANING   # d'abord le nettoyage
    assert rules.consultative_suggestion(M.MINING, p) == M.LABELING  # la règle consultative existe aussi


def test_consultative_imbalance_before_mining_only():
    p = prof(P.CLASS_IMBALANCE)
    assert rules.consultative_suggestion(M.MINING, p) == M.LABELING
    assert rules.consultative_rule(M.MINING, p).kind == rules.CONSULTATIVE
    for other in (M.ANALYSIS, M.CLEANING, M.LABELING):
        assert rules.consultative_suggestion(other, p) is None
    assert rules.consultative_suggestion(M.MINING, prof()) is None


def test_allowed_modules():
    assert rules.allowed_modules(prof()) == set(M)
    assert rules.allowed_modules(prof(P.NOISE)) == {M.CLEANING, M.ANALYSIS}


def test_no_way_to_bypass_a_blocking_rule():
    for fn in (rules.blocking_rule, rules.blocking_prerequisite, rules.allowed_modules):
        assert not {"force", "ignore", "skip", "bypass", "override"} & set(inspect.signature(fn).parameters)


def test_rule_names_are_unique_and_documented():
    names = [r.name for r in rules.RULES]
    assert len(names) == len(set(names)) and all(r.reason for r in rules.RULES)