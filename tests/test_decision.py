import itertools

import pytest

from backend.contract import (
    Action, Decision, Instruction, LabelingTask, ModuleName as M, Problem, ProblemType as P, Profile,
)
from backend.orchestrator import decision as dec


def prof(*types, **counts) -> Profile:
    return Profile(dataset_id="t", data_version=1,
                   problems=[Problem(type=t, count=counts.get(t.value, 1), detail=f"d-{t.value}")
                             for t in types])


def test_nominal_launch_clean_data():
    d = dec.decide(M.MINING, prof())
    assert d.action == Action.LAUNCH and d.target_module == M.MINING
    assert any("lancement" in line for line in d.trace)


def test_redirect_sends_the_exact_list_of_cleaning_problems():
    p = prof(P.MISSING_VALUES, P.DUPLICATES, P.CLASS_IMBALANCE, P.UNLABELED)
    d = dec.decide(M.LABELING, p)
    assert d.action == Action.REDIRECT and d.target_module == M.CLEANING
    assert [x.type for x in d.instruction.problems_to_fix] == [P.MISSING_VALUES, P.DUPLICATES]
    assert any("R1_" in line for line in d.trace)


def test_ignore_suggestion_cannot_bypass_a_blocking_rule():
    d = dec.decide(M.MINING, prof(P.MISSING_VALUES, P.CLASS_IMBALANCE), ignore_suggestion=True)
    assert d.action == Action.REDIRECT and d.target_module == M.CLEANING


def test_suggestion_then_ignored_then_launch():
    p = prof(P.CLASS_IMBALANCE)
    s = dec.decide(M.MINING, p)
    assert s.action == Action.SUGGEST and s.target_module == M.LABELING
    assert s.instruction.labeling_task == LabelingTask.BALANCE and any("R2_" in t for t in s.trace)
    assert dec.decide(M.MINING, p, ignore_suggestion=True).action == Action.LAUNCH


def test_labeling_task_is_label_balance_or_both():
    assert dec.decide(M.LABELING, prof(P.UNLABELED)).instruction.labeling_task == LabelingTask.LABEL
    assert dec.decide(M.LABELING, prof(P.CLASS_IMBALANCE)).instruction.labeling_task == LabelingTask.BALANCE
    assert dec.decide(M.LABELING, prof(P.UNLABELED, P.SMALL_DATASET)).instruction.labeling_task == LabelingTask.BOTH


def test_nothing_to_do_finishes_instead_of_launching_empty():
    d = dec.decide(M.CLEANING, prof(P.CLASS_IMBALANCE))
    assert d.action == Action.FINISH and "propres" in d.message
    d = dec.decide(M.LABELING, prof())
    assert d.action == Action.FINISH


def test_cleaning_launch_carries_its_list():
    d = dec.decide(M.CLEANING, prof(P.ENCODING, P.CLASS_IMBALANCE))
    assert d.action == Action.LAUNCH
    assert [x.type for x in d.instruction.problems_to_fix] == [P.ENCODING]


def test_baseline_label():
    assert dec.baseline_label(prof()) == dec.NEED_READY
    assert dec.baseline_label(prof(P.CLASS_IMBALANCE)) == dec.NEED_LABELING
    assert dec.baseline_label(prof(P.CLASS_IMBALANCE, P.BLUR)) == dec.NEED_CLEANING


def test_is_valid_rejects_forbidden_decisions():
    dirty = prof(P.MISSING_VALUES)
    bad = Decision(action=Action.LAUNCH, target_module=M.MINING,
                   instruction=Instruction(target_module=M.MINING))
    assert not dec.is_valid(bad, M.MINING, dirty)
    assert dec.is_valid(dec.decide(M.MINING, dirty), M.MINING, dirty)
    empty_clean = Decision(action=Action.LAUNCH, target_module=M.CLEANING,
                           instruction=Instruction(target_module=M.CLEANING))
    assert not dec.is_valid(empty_clean, M.CLEANING, dirty)          # consigne vide
    assert not dec.is_valid(Decision(action=Action.LAUNCH), M.MINING, prof())


TYPES = [P.MISSING_VALUES, P.NOISE, P.ENCODING, P.CLASS_IMBALANCE, P.UNLABELED, P.SMALL_DATASET, P.BLUR]


@pytest.mark.parametrize("chosen", list(M))
def test_decide_is_always_valid_and_never_empty(chosen):
    for r in range(len(TYPES) + 1):
        for combo in itertools.combinations(TYPES, r):
            p = prof(*combo)
            for ignore in (False, True):
                d = dec.decide(chosen, p, ignore_suggestion=ignore)
                assert dec.is_valid(d, chosen, p), (chosen, combo, ignore, d.action)
                assert d.trace