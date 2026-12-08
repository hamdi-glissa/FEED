"""Consigne transmise au module cible : ce que l'orchestrateur demande EXACTEMENT.

  Nettoyage                : la liste des problèmes détectés qu'il sait corriger, rien d'autre
                             (jamais la pipeline complète), dans un ordre fixe.
  Module 3 (Étiquetage)    : la tâche — équilibrage, étiquetage, ou les deux.
  Analyse / Fouille        : aucune consigne particulière.
Elle est construite à partir d'un profil FRAIS : si un module ne corrige qu'une partie des
problèmes, le re-profilage donne une nouvelle consigne avec uniquement ce qui reste.
"""
from __future__ import annotations

from typing import Optional

from backend.contract import (
    PROBLEM_TO_MODULE, Instruction, LabelingTask, ModuleName, Problem, ProblemType, Profile,
)
from backend.orchestrator.perception import has_problem, problems_for

PURPOSE_CHOSEN = "chosen"                # le module est celui voulu par l'utilisateur
PURPOSE_BEFORE_MINING = "before_mining"  # suggestion avant une fouille : seul l'équilibrage compte

# Ordre fixe des corrections = ordre de l'énumération ProblemType (identique à cleaning.CSV_ORDER)
_ORDER = {t: i for i, t in enumerate(ProblemType)}


def cleaning_problems(profile: Profile) -> list[Problem]:
    """Problèmes de nettoyage détectés : sans doublon de type, ordre fixe, copies indépendantes."""
    seen, out = set(), []
    for p in sorted(problems_for(profile, ModuleName.CLEANING), key=lambda p: _ORDER[p.type]):
        if p.type not in seen:
            seen.add(p.type)
            out.append(p.model_copy(deep=True))
    return out


def labeling_task(profile: Profile, purpose: str = PURPOSE_CHOSEN) -> Optional[LabelingTask]:
    unlabeled = has_problem(profile, ProblemType.UNLABELED)
    to_balance = (has_problem(profile, ProblemType.CLASS_IMBALANCE)
                  or has_problem(profile, ProblemType.SMALL_DATASET))
    if purpose == PURPOSE_BEFORE_MINING:      # la fouille n'a pas besoin d'étiquettes
        return LabelingTask.BALANCE if to_balance else None
    if unlabeled and to_balance:
        return LabelingTask.BOTH
    if unlabeled:
        return LabelingTask.LABEL
    if to_balance:
        return LabelingTask.BALANCE
    return None


def build_instruction(target: ModuleName, profile: Profile, purpose: str = PURPOSE_CHOSEN,
                      class_names: Optional[list] = None, params: Optional[dict] = None) -> Instruction:
    """class_names / params viennent de l'utilisateur ; class_names n'est gardé que si l'on étiquette."""
    instr = Instruction(target_module=target, params=dict(params or {}))
    label_col = (profile.indicators or {}).get("label_column")
    if target in (ModuleName.CLEANING, ModuleName.LABELING) and label_col:
        instr.params.setdefault("label_column", label_col)   # le module n'y touche / s'y appuie
    if target == ModuleName.CLEANING:
        instr.problems_to_fix = cleaning_problems(profile)
    elif target == ModuleName.LABELING:
        instr.labeling_task = labeling_task(profile, purpose)
        if class_names and instr.labeling_task in (LabelingTask.LABEL, LabelingTask.BOTH):
            instr.class_names = list(class_names)
    return instr


def validate(instruction: Instruction, profile: Profile) -> list[str]:
    """Liste des incohérences de la consigne avec le profil ([] = consigne valide)."""
    errors, target = [], instruction.target_module
    if target == ModuleName.CLEANING:
        types = [p.type for p in instruction.problems_to_fix]
        if not types:
            errors.append("consigne de nettoyage vide")
        if len(types) != len(set(types)):
            errors.append("type de problème répété")
        detected = {p.type for p in profile.problems}
        for t in types:
            if t not in detected:
                errors.append(f"{t.value} n'est pas détecté dans le profil")
            elif PROBLEM_TO_MODULE[t] != ModuleName.CLEANING:
                errors.append(f"{t.value} n'est pas du ressort du Nettoyage")
        if instruction.labeling_task is not None:
            errors.append("tâche d'étiquetage dans une consigne de nettoyage")
    else:
        if instruction.problems_to_fix:
            errors.append("liste de corrections dans une consigne qui n'est pas du Nettoyage")
    if target == ModuleName.LABELING:
        task = instruction.labeling_task
        unlabeled = has_problem(profile, ProblemType.UNLABELED)
        to_balance = (has_problem(profile, ProblemType.CLASS_IMBALANCE)
                      or has_problem(profile, ProblemType.SMALL_DATASET))
        if task is None:
            errors.append("tâche d'étiquetage manquante")
        if task in (LabelingTask.LABEL, LabelingTask.BOTH) and not unlabeled:
            errors.append("étiquetage demandé mais les données sont déjà étiquetées")
        if task in (LabelingTask.BALANCE, LabelingTask.BOTH) and not to_balance:
            errors.append("équilibrage demandé mais aucun déséquilibre ni petit jeu détecté")
    elif instruction.labeling_task is not None and target != ModuleName.CLEANING:
        errors.append("tâche d'étiquetage dans une consigne qui n'est pas pour le Module 3")
    if instruction.class_names is not None:
        names = instruction.class_names
        if instruction.labeling_task not in (LabelingTask.LABEL, LabelingTask.BOTH):
            errors.append("class_names n'a de sens que pour étiqueter")
        if not names or any(not str(n).strip() for n in names) or len(set(names)) != len(names):
            errors.append("class_names doit contenir des noms non vides et distincts")
    return errors


def describe(instruction: Instruction) -> str:
    """Résumé d'une ligne pour la trace."""
    if instruction.target_module == ModuleName.CLEANING:
        types = ", ".join(p.type.value for p in instruction.problems_to_fix) or "aucune"
        return f"consigne au Nettoyage : corriger {len(instruction.problems_to_fix)} problème(s) ({types})"
    if instruction.target_module == ModuleName.LABELING:
        task = {LabelingTask.BALANCE: "équilibrage", LabelingTask.LABEL: "étiquetage",
                LabelingTask.BOTH: "étiquetage et équilibrage", None: "aucune tâche"}[instruction.labeling_task]
        names = f", classes nommées par l'utilisateur ({len(instruction.class_names)})" if instruction.class_names else ""
        return f"consigne au Module 3 : {task}{names}"
    return f"consigne à « {instruction.target_module.value} » : aucune consigne particulière"