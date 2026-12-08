from backend.contract import (
    Action, Decision, Instruction, LabelingTask as T, ModuleName as M, Problem, ProblemType as P, Profile,
)
from backend.orchestrator import decision as dec
from backend.orchestrator import instructions as ins


def prof(*types, label_column=None, **counts) -> Profile:
    ind = {"label_column": label_column} if label_column else {}
    return Profile(dataset_id="t", data_version=1, indicators=ind,
                   problems=[Problem(type=t, count=counts.get(t.value, 1), detail=f"d-{t.value}")
                             for t in types])


# ---------------- Nettoyage : liste exacte ----------------
def test_cleaning_gets_exactly_the_detected_cleaning_problems_in_fixed_order():
    p = prof(P.DUPLICATES, P.CLASS_IMBALANCE, P.ENCODING, P.UNLABELED, P.MISSING_VALUES)
    got = ins.build_instruction(M.CLEANING, p)
    assert [x.type for x in got.problems_to_fix] == [P.ENCODING, P.MISSING_VALUES, P.DUPLICATES]
    assert got.labeling_task is None


def test_cleaning_list_is_a_copy_and_has_no_repeated_type():
    p = prof(P.MISSING_VALUES, P.MISSING_VALUES)
    got = ins.build_instruction(M.CLEANING, p)
    assert len(got.problems_to_fix) == 1
    got.problems_to_fix[0].count = 999
    assert p.problems[0].count == 1                      # le profil n'est pas modifié par le module


def test_nothing_detected_means_empty_list_and_invalid_instruction():
    got = ins.build_instruction(M.CLEANING, prof(P.CLASS_IMBALANCE))
    assert got.problems_to_fix == [] and ins.validate(got, prof(P.CLASS_IMBALANCE))


def test_partial_fix_gives_a_new_instruction_with_only_what_remains():
    before = prof(P.MISSING_VALUES, P.DUPLICATES, P.ENCODING)
    after = prof(P.DUPLICATES)                            # le module n'a corrigé que 2 problèmes
    assert [x.type for x in ins.build_instruction(M.CLEANING, before).problems_to_fix] == \
        [P.ENCODING, P.MISSING_VALUES, P.DUPLICATES]
    assert [x.type for x in ins.build_instruction(M.CLEANING, after).problems_to_fix] == [P.DUPLICATES]


# ---------------- Module 3 : tâche ----------------
def test_labeling_task_balance_label_or_both():
    assert ins.labeling_task(prof(P.CLASS_IMBALANCE)) == T.BALANCE
    assert ins.labeling_task(prof(P.SMALL_DATASET)) == T.BALANCE
    assert ins.labeling_task(prof(P.UNLABELED)) == T.LABEL
    assert ins.labeling_task(prof(P.UNLABELED, P.SMALL_DATASET)) == T.BOTH
    assert ins.labeling_task(prof()) is None


def test_before_mining_only_balance_is_requested():
    assert ins.labeling_task(prof(P.UNLABELED, P.SMALL_DATASET), ins.PURPOSE_BEFORE_MINING) == T.BALANCE
    assert ins.labeling_task(prof(P.UNLABELED), ins.PURPOSE_BEFORE_MINING) is None


def test_class_names_are_kept_only_when_labeling():
    names = ["chat", "chien"]
    assert ins.build_instruction(M.LABELING, prof(P.UNLABELED), class_names=names).class_names == names
    assert ins.build_instruction(M.LABELING, prof(P.UNLABELED, P.SMALL_DATASET),
                                 class_names=names).class_names == names
    assert ins.build_instruction(M.LABELING, prof(P.CLASS_IMBALANCE), class_names=names).class_names is None
    assert ins.build_instruction(M.CLEANING, prof(P.ENCODING), class_names=names).class_names is None
    assert ins.build_instruction(M.MINING, prof(), class_names=names).class_names is None


def test_label_column_is_passed_as_param():
    got = ins.build_instruction(M.CLEANING, prof(P.ENCODING, label_column="y"))
    assert got.params == {"label_column": "y"}
    assert ins.build_instruction(M.ANALYSIS, prof(label_column="y")).params == {}
    assert ins.build_instruction(M.CLEANING, prof(P.ENCODING), params={"a": 1}).params == {"a": 1}


def test_analysis_and_mining_have_no_specific_instruction():
    for m in (M.ANALYSIS, M.MINING):
        got = ins.build_instruction(m, prof(P.MISSING_VALUES))
        assert got.problems_to_fix == [] and got.labeling_task is None and not ins.validate(got, prof())


# ---------------- Validation ----------------
def test_validate_catches_inconsistent_instructions():
    p = prof(P.MISSING_VALUES, P.CLASS_IMBALANCE)
    bad_type = Instruction(target_module=M.CLEANING, problems_to_fix=[Problem(type=P.CLASS_IMBALANCE)])
    assert any("pas du ressort" in e for e in ins.validate(bad_type, p))
    absent = Instruction(target_module=M.CLEANING, problems_to_fix=[Problem(type=P.ENCODING)])
    assert any("pas détecté" in e for e in ins.validate(absent, p))
    no_task = Instruction(target_module=M.LABELING)
    assert any("manquante" in e for e in ins.validate(no_task, p))
    label_on_labeled = Instruction(target_module=M.LABELING, labeling_task=T.LABEL)
    assert any("déjà étiquetées" in e for e in ins.validate(label_on_labeled, p))
    balance_nothing = Instruction(target_module=M.LABELING, labeling_task=T.BALANCE)
    assert any("aucun déséquilibre" in e for e in ins.validate(balance_nothing, prof()))
    stray = Instruction(target_module=M.MINING, problems_to_fix=[Problem(type=P.MISSING_VALUES)])
    assert ins.validate(stray, p)
    names = Instruction(target_module=M.LABELING, labeling_task=T.LABEL, class_names=["a", "a"])
    assert any("distincts" in e for e in ins.validate(names, prof(P.UNLABELED)))
    names2 = Instruction(target_module=M.LABELING, labeling_task=T.BALANCE, class_names=["a"])
    assert any("pour étiqueter" in e for e in ins.validate(names2, p))


def test_describe_is_one_readable_line():
    c = ins.build_instruction(M.CLEANING, prof(P.ENCODING, P.DUPLICATES))
    assert ins.describe(c) == "consigne au Nettoyage : corriger 2 problème(s) (encoding, duplicates)"
    assert "équilibrage" in ins.describe(ins.build_instruction(M.LABELING, prof(P.CLASS_IMBALANCE)))
    assert "classes nommées" in ins.describe(
        ins.build_instruction(M.LABELING, prof(P.UNLABELED), class_names=["a", "b"]))


# ---------------- Intégration avec la décision ----------------
def test_decision_carries_the_exact_instruction_and_traces_it():
    d = dec.decide(M.MINING, prof(P.MISSING_VALUES, P.UNLABELED, P.CLASS_IMBALANCE))
    assert d.action == Action.REDIRECT
    assert [x.type for x in d.instruction.problems_to_fix] == [P.MISSING_VALUES]
    assert any(t.startswith("consigne au Nettoyage") for t in d.trace)


def test_suggestion_instruction_is_balance_only():
    d = dec.decide(M.MINING, prof(P.CLASS_IMBALANCE))
    assert d.action == Action.SUGGEST and d.instruction.labeling_task == T.BALANCE


def test_class_names_flow_through_decide():
    d = dec.decide(M.LABELING, prof(P.UNLABELED), class_names=["chat", "chien"])
    assert d.action == Action.LAUNCH and d.instruction.class_names == ["chat", "chien"]
    assert dec.is_valid(d, M.LABELING, prof(P.UNLABELED))


def test_is_valid_rejects_an_inconsistent_instruction():
    p = prof(P.UNLABELED)
    bad = Decision(action=Action.LAUNCH, target_module=M.LABELING,
                   instruction=Instruction(target_module=M.LABELING, labeling_task=T.BALANCE))
    assert not dec.is_valid(bad, M.LABELING, p)