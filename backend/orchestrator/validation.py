"""Validation du rapport d'un module par RE-PROFILAGE.

L'orchestrateur ne croit pas le rapport sur parole : il re-profile les données modifiées et
compare ce qui était visé par la consigne avec ce qui reste. Le verdict ne dépend que du
profil, jamais de ce que le rapport affirme.
  RESOLVED     tout ce qui était visé est corrigé (ou rien n'était visé : Analyse, Fouille)
  PARTIAL      une partie est corrigée, il reste des problèmes visés  -> on relance sur le reste
  NO_PROGRESS  rien ne s'est amélioré                                  -> arrêt (évite la boucle)
  FAILED       rapport en échec ou incohérent                          -> arrêt
Termine toujours : sur les problèmes visés, le nombre de types ne peut que baisser, et à types
égaux la somme des éléments touchés doit baisser, sinon c'est NO_PROGRESS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from backend.contract import (
    DatasetInfo, Decision, LabelingTask, ModuleName, Problem, ProblemType, Profile,
    Report, ReportStatus,
)
from backend.orchestrator.perception import made_progress
from backend.profiling import engine


class Verdict(str, Enum):
    RESOLVED = "resolved"
    PARTIAL = "partial"
    NO_PROGRESS = "no_progress"
    FAILED = "failed"


@dataclass
class Validation:
    verdict: Verdict
    targeted: list = field(default_factory=list)      # problèmes visés AVANT (list[Problem])
    remaining: list = field(default_factory=list)     # problèmes visés qui restent APRÈS
    fixed: list = field(default_factory=list)         # types corrigés (list[ProblemType])
    new_problems: list = field(default_factory=list)  # types apparus pendant le traitement
    new_version: int = 0
    profile: Optional[Profile] = None
    reason: str = ""
    trace: list = field(default_factory=list)


_LABELING_TARGETS = {
    LabelingTask.LABEL: {ProblemType.UNLABELED},
    LabelingTask.BALANCE: {ProblemType.CLASS_IMBALANCE, ProblemType.SMALL_DATASET},
    LabelingTask.BOTH: {ProblemType.UNLABELED, ProblemType.CLASS_IMBALANCE, ProblemType.SMALL_DATASET},
}


def targeted_types(decision: Decision) -> set:
    """Types de problèmes que la consigne demandait de traiter."""
    ins = decision.instruction
    if ins is None:
        return set()
    if ins.target_module == ModuleName.CLEANING:
        return {p.type for p in ins.problems_to_fix}
    if ins.target_module == ModuleName.LABELING and ins.labeling_task is not None:
        return set(_LABELING_TARGETS[ins.labeling_task])
    return set()


def _before_problems(decision: Decision, snapshot: Optional[list], targeted: set) -> list:
    """Problèmes visés avant le module : depuis le profil d'avant si connu, sinon la consigne."""
    if snapshot is not None:
        return [p for p in snapshot if p.type in targeted]
    given = {p.type: p for p in decision.instruction.problems_to_fix} if decision.instruction else {}
    # compteur inconnu (étiquetage) : 0, de sorte que seule la disparition d'un type compte
    return [given.get(t) or Problem(type=t, count=0) for t in sorted(targeted, key=lambda t: t.value)]


def validate_report(info: DatasetInfo, decision: Decision, report: Report,
                    before: Optional[list] = None, profiler=engine) -> Validation:
    """`before` : problèmes du profil pris AVANT l'exécution (optionnel, plus précis)."""
    module = decision.target_module
    trace = [f"rapport reçu de « {module.value} » : {report.status.value}"]

    if report.status == ReportStatus.FAILED:
        return Validation(Verdict.FAILED, reason=report.summary or "échec sans détail",
                          new_version=info.data_version, trace=trace + ["rapport en échec : arrêt"])
    if report.module != module or report.dataset_id != info.dataset_id:
        why = (f"rapport de « {report.module.value} » sur {report.dataset_id}, "
               f"attendu « {module.value} » sur {info.dataset_id}")
        return Validation(Verdict.FAILED, reason=why, new_version=info.data_version,
                          trace=trace + [f"rapport incohérent : {why}"])

    # on ne croit pas le rapport sur parole : on note ses incohérences, on tranche sur le profil
    new_version = max(info.data_version, report.data_version_after or 0)
    changed = new_version > info.data_version
    if report.actions_done and not changed:
        trace.append("attention : des actions sont annoncées mais data_version n'a pas augmenté "
                     "(le profilage détecte tout de même une modification du fichier)")
    if changed and not report.actions_done:
        trace.append("attention : data_version a augmenté mais aucune action n'est annoncée")
    trace.append(f"re-profilage des données (version {info.data_version} → {new_version})")

    profiler.invalidate(info.dataset_id)
    profile = profiler.get_profile(info.model_copy(update={"data_version": new_version}))

    targeted_set = targeted_types(decision)
    targeted = _before_problems(decision, before, targeted_set)
    remaining = [p for p in profile.problems if p.type in targeted_set]
    remaining_types = {p.type for p in remaining}
    fixed = sorted({p.type for p in targeted if p.type not in remaining_types}, key=lambda t: t.value)
    new_problems = []
    if before is not None:
        old_types = {p.type for p in before}
        new_problems = [p.type for p in profile.problems if p.type not in old_types]
    if new_problems:
        trace.append("problèmes apparus pendant le traitement : " + ", ".join(t.value for t in new_problems))

    if not targeted_set or not remaining:
        verdict = Verdict.RESOLVED
        trace.append("re-profilage : tout ce qui était visé est corrigé" if targeted_set
                     else "re-profilage : aucune correction n'était demandée à ce module")
    elif made_progress(targeted, remaining):
        verdict = Verdict.PARTIAL
        trace.append("re-profilage : amélioration partielle, reste " + ", ".join(
            t.value for t in sorted(remaining_types, key=lambda t: t.value)))
    else:
        verdict = Verdict.NO_PROGRESS
        trace.append("re-profilage : aucune amélioration constatée : arrêt")
    return Validation(verdict, targeted, remaining, fixed, new_problems, new_version, profile,
                      trace=trace)