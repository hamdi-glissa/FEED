"""Validation par re-profilage : verdicts, méfiance envers le rapport, incohérences."""
from backend.contract import (
    Action, DatasetInfo, DatasetType, Decision, Instruction, LabelingTask as T, ModuleName as M,
    Problem, ProblemType as P, Profile, Report, ReportStatus,
)
from backend.orchestrator import validation as val
from backend.orchestrator.validation import Verdict


class FakeProfiler:
    """Renvoie un profil prédéfini ; mémorise la version demandée."""
    def __init__(self, *problems):
        self.problems, self.versions, self.invalidated = list(problems), [], []

    def get_profile(self, info):
        self.versions.append(info.data_version)
        return Profile(dataset_id=info.dataset_id, data_version=info.data_version, problems=self.problems)

    def invalidate(self, dataset_id):
        self.invalidated.append(dataset_id)


def prob(t, n=5):
    return Problem(type=t, count=n)


INFO = DatasetInfo(dataset_id="d", user_id="u", name="d.csv", type=DatasetType.CSV, path="x", data_version=3)


def cleaning_decision(*problems):
    return Decision(action=Action.REDIRECT, target_module=M.CLEANING,
                    instruction=Instruction(target_module=M.CLEANING, problems_to_fix=list(problems)))


def report(module=M.CLEANING, version=4, status=ReportStatus.DONE, actions=("x",), dataset="d", summary=""):
    return Report(dataset_id=dataset, module=module, status=status, data_version_after=version,
                  actions_done=list(actions), summary=summary)


def run(decision, rep, *after, before=None):
    fp = FakeProfiler(*after)
    return val.validate_report(INFO, decision, rep, before, profiler=fp), fp


def test_resolved_when_nothing_targeted_remains():
    v, fp = run(cleaning_decision(prob(P.MISSING_VALUES, 9), prob(P.DUPLICATES, 3)), report(), prob(P.CLASS_IMBALANCE))
    assert v.verdict == Verdict.RESOLVED and v.remaining == []
    assert set(v.fixed) == {P.MISSING_VALUES, P.DUPLICATES}
    assert fp.invalidated == ["d"] and fp.versions == [4]          # re-profilage à la NOUVELLE version
    assert INFO.data_version == 3                                  # info d'origine non modifiée ici


def test_partial_when_some_remain_and_progress():
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES, 9), prob(P.DUPLICATES, 3)), report(), prob(P.DUPLICATES, 3))
    assert v.verdict == Verdict.PARTIAL and [p.type for p in v.remaining] == [P.DUPLICATES]
    assert v.fixed == [P.MISSING_VALUES]


def test_partial_when_same_type_but_fewer_elements():
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES, 9)), report(), prob(P.MISSING_VALUES, 4))
    assert v.verdict == Verdict.PARTIAL


def test_no_progress_when_nothing_changed():
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES, 9)), report(), prob(P.MISSING_VALUES, 9))
    assert v.verdict == Verdict.NO_PROGRESS and any("arrêt" in t for t in v.trace)
    v2, _ = run(cleaning_decision(prob(P.MISSING_VALUES, 9)), report(), prob(P.MISSING_VALUES, 12))
    assert v2.verdict == Verdict.NO_PROGRESS                       # pire = pas un progrès


def test_report_is_not_believed_on_its_word():
    lying = report(version=9, actions=("tout corrigé",), summary="tout est parfait")
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES, 9)), lying, prob(P.MISSING_VALUES, 9))
    assert v.verdict == Verdict.NO_PROGRESS


def test_inconsistent_report_fields_are_noted_not_trusted():
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES)), report(version=3, actions=("a",)))
    assert v.verdict == Verdict.RESOLVED and any("data_version n'a pas augmenté" in t for t in v.trace)
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES)), report(version=4, actions=()))
    assert any("aucune action n'est annoncée" in t for t in v.trace)


def test_version_never_goes_backwards():
    v, fp = run(cleaning_decision(prob(P.MISSING_VALUES)), report(version=1))
    assert v.new_version == 3 and fp.versions == [3]


def test_failed_or_mismatched_reports_stop_without_reprofiling():
    v, fp = run(cleaning_decision(prob(P.MISSING_VALUES)),
                report(status=ReportStatus.FAILED, summary="disque plein"))
    assert v.verdict == Verdict.FAILED and v.reason == "disque plein" and fp.versions == []
    v, fp = run(cleaning_decision(prob(P.MISSING_VALUES)), report(module=M.LABELING))
    assert v.verdict == Verdict.FAILED and "attendu « cleaning »" in v.reason and fp.versions == []
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES)), report(dataset="autre"))
    assert v.verdict == Verdict.FAILED


def test_analysis_and_mining_have_nothing_to_validate():
    for m in (M.ANALYSIS, M.MINING):
        d = Decision(action=Action.LAUNCH, target_module=m, instruction=Instruction(target_module=m))
        v, _ = run(d, report(module=m, version=3, actions=()), prob(P.MISSING_VALUES))
        assert v.verdict == Verdict.RESOLVED and v.remaining == []


def test_labeling_targets_follow_the_task():
    both = Decision(action=Action.LAUNCH, target_module=M.LABELING,
                    instruction=Instruction(target_module=M.LABELING, labeling_task=T.BOTH))
    assert val.targeted_types(both) == {P.UNLABELED, P.CLASS_IMBALANCE, P.SMALL_DATASET}
    v, _ = run(both, report(module=M.LABELING), prob(P.CLASS_IMBALANCE, 5), before=[
        prob(P.UNLABELED, 0), prob(P.CLASS_IMBALANCE, 5)])
    assert v.verdict == Verdict.PARTIAL and v.fixed == [P.UNLABELED]     # seul ce qui existait avant et a disparu
    only_balance = Decision(action=Action.LAUNCH, target_module=M.LABELING,
                            instruction=Instruction(target_module=M.LABELING, labeling_task=T.BALANCE))
    v, _ = run(only_balance, report(module=M.LABELING), prob(P.CLASS_IMBALANCE, 5), before=[prob(P.CLASS_IMBALANCE, 5)])
    assert v.verdict == Verdict.NO_PROGRESS
    v, _ = run(only_balance, report(module=M.LABELING), prob(P.CLASS_IMBALANCE, 40), before=[prob(P.CLASS_IMBALANCE, 5)])
    assert v.verdict == Verdict.NO_PROGRESS                     # compteur plus grand = pas de progrès


def test_new_problems_created_by_the_module_are_reported():
    v, _ = run(cleaning_decision(prob(P.MISSING_VALUES)), report(), prob(P.DUPLICATES),
               before=[prob(P.MISSING_VALUES)])
    assert v.verdict == Verdict.RESOLVED and v.new_problems == [P.DUPLICATES]
    assert any("apparus" in t for t in v.trace)