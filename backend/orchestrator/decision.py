"""Couche 3 — Décision.

  decide_rules : baseline à base de règles (référence de comparaison ET filet de sécurité).
  decide       : consulte en plus le classifieur, s'il est fourni ; il ne tranche que dans la
                 zone consultative (confirmer ou écarter une suggestion) et ne lève JAMAIS une
                 règle bloquante. Absent, peu sûr ou invalide -> les règles décident.
Ordre des règles : bloquante -> module choisi sans objet -> consultative -> lancement.
Trace : profil lu -> règles déclenchées -> avis du classifieur (chemin de l'arbre en phrases)
        -> décision finale.
"""
from typing import Optional

from backend.orchestrator.classifier import DecisionClassifier

from backend.contract import (
    Action, Decision, Instruction, LabelingTask, ModuleName, ProblemType, Profile,
)
from backend.orchestrator import rules
from backend.orchestrator import instructions, messages
from backend.orchestrator.perception import problems_for

# Cible commune baseline / classifieur : de quoi les données ont-elles besoin avant tout ?
NEED_CLEANING = "cleaning"   # des défauts à corriger
NEED_LABELING = "labeling"   # propres, mais à étiqueter / équilibrer
NEED_READY = "ready"         # rien à faire avant le module choisi


def baseline_label(profile: Profile) -> str:
    """Prédiction de la baseline sur la cible à 3 classes (pour la comparaison au classifieur)."""
    if problems_for(profile, ModuleName.CLEANING):
        return NEED_CLEANING
    if problems_for(profile, ModuleName.LABELING):
        return NEED_LABELING
    return NEED_READY


def _profile_line(profile: Profile) -> str:
    if not profile.problems:
        return "profil lu : aucun problème détecté"
    return "profil lu : " + ", ".join(
        f"{p.type.value} ({p.count})" if p.count else p.type.value for p in profile.problems)


def decide_rules(chosen: ModuleName, profile: Profile, ignore_suggestion: bool = False,
                 class_names: Optional[list] = None) -> Decision:
    """Baseline : décision par règles seules."""
    trace = [f"module choisi par l'utilisateur : {chosen.value}", _profile_line(profile)]

    # 1. Garde-fou bloquant -> redirection obligatoire (aucun contournement)
    block = rules.blocking_rule(chosen, profile)
    if block is not None:
        trace.append(f"règle bloquante déclenchée : {block.name} ({block.reason})")
        instruction = instructions.build_instruction(block.required, profile)
        trace.append(instructions.describe(instruction))
        return Decision(
            action=Action.REDIRECT,
            target_module=block.required,
            instruction=instruction,
            message=messages.redirect(chosen, block.required, instruction.problems_to_fix),
            trace=trace,
        )

    # 2. Module choisi sans objet : rien à lui envoyer, on ne lance pas à vide
    if chosen == ModuleName.CLEANING and not problems_for(profile, ModuleName.CLEANING):
        trace.append("aucun problème de nettoyage détecté : rien à corriger")
        return Decision(action=Action.FINISH, target_module=chosen,
                        message="Les données sont déjà propres : rien à nettoyer.", trace=trace)
    if chosen == ModuleName.LABELING and instructions.labeling_task(profile) is None:
        trace.append("ni étiquettes manquantes ni déséquilibre détectés : rien à faire")
        return Decision(action=Action.FINISH, target_module=chosen,
                        message="Aucun étiquetage ni équilibrage nécessaire.", trace=trace)

    # 3. Garde-fou consultatif -> suggestion refusable
    soft = None if ignore_suggestion else rules.consultative_rule(chosen, profile)
    if soft is not None:
        trace.append(f"règle consultative déclenchée : {soft.name} ({soft.reason})")
        instruction = instructions.build_instruction(
            soft.required, profile, purpose=instructions.PURPOSE_BEFORE_MINING)
        trace.append(instructions.describe(instruction))
        trace.append("suggestion facultative : l'utilisateur peut accepter ou ignorer")
        return Decision(
            action=Action.SUGGEST,
            target_module=soft.required,
            instruction=instruction,
            message=messages.suggestion(
                chosen, soft.required,
                [p for p in profile.problems
                 if p.type in (ProblemType.CLASS_IMBALANCE, ProblemType.SMALL_DATASET)]),
            trace=trace,
        )

    # 4. Le module choisi est adapté : on le lance
    trace.append("aucun obstacle : lancement du module choisi")
    instruction = instructions.build_instruction(chosen, profile, class_names=class_names)
    trace.append(instructions.describe(instruction))
    return Decision(action=Action.LAUNCH, target_module=chosen, instruction=instruction, trace=trace)


def _conclusion(d: Decision) -> str:
    target = f" « {d.target_module.value} »" if d.target_module else ""
    return f"décision finale : {d.action.value}{target}"


def decide(chosen: ModuleName, profile: Profile, ignore_suggestion: bool = False,
           classifier: Optional[DecisionClassifier] = None,
           class_names: Optional[list] = None) -> Decision:
    """Décision complète avec trace. Sans classifieur : identique à decide_rules."""
    base = decide_rules(chosen, profile, ignore_suggestion, class_names)
    final, notes = base, []
    pred = classifier.predict(profile) if classifier is not None else None

    if classifier is None:
        pass
    elif pred is None:
        notes.append("classifieur non applicable à ce type de données : les règles décident")
    else:
        notes.append(f"classifieur ({classifier.kind}) : besoin = {pred.label} "
                     f"(confiance {pred.confidence:.0%})")
        notes += [f"  · {line}" for line in pred.trace]
        if not pred.reliable:
            notes.append("prédiction peu sûre ou invalide : les règles décident")
        elif base.action == Action.SUGGEST:             # seule zone où il tranche
            if pred.label == "labeling":
                notes.append("le classifieur confirme la suggestion")
            else:
                alt = decide_rules(chosen, profile, ignore_suggestion=True, class_names=class_names)
                if is_valid(alt, chosen, profile):
                    notes.append(f"le classifieur juge la suggestion inutile (besoin = {pred.label}) : "
                                 "elle est écartée")
                    final = alt
                else:
                    notes.append("décision du classifieur invalide : les règles décident")
        elif base.action == Action.REDIRECT and pred.label != "cleaning":
            notes.append("avis non retenu : une règle bloquante ne peut pas être levée")
        elif base.action == Action.LAUNCH and pred.label == "cleaning":
            notes.append("avis non retenu : aucun problème précis à envoyer au Nettoyage")

    trace = list(base.trace) if final is base else list(base.trace) + [f"→ {final.trace[-1]}"]
    trace += notes
    trace.append(_conclusion(final))
    return final.model_copy(update={"trace": trace})


def is_valid(decision: Decision, chosen: ModuleName, profile: Profile) -> bool:
    """Filet de sécurité : la décision respecte-t-elle les garde-fous ?

    À appliquer à toute décision venant d'ailleurs (futur classifieur) ; invalide -> `decide`.
    """
    target, act = decision.target_module, decision.action
    if act in (Action.FINISH, Action.STOP):
        return True
    if target is None or decision.instruction is None or decision.instruction.target_module != target:
        return False
    if instructions.validate(decision.instruction, profile):   # consigne incohérente avec le profil
        return False
    block = rules.blocking_rule(chosen, profile)
    if act == Action.REDIRECT:
        return block is not None and target == block.required
    if block is not None or target not in rules.allowed_modules(profile):
        return False                                    # lancer / suggérer malgré une règle bloquante
    if act == Action.SUGGEST:
        soft = rules.consultative_rule(chosen, profile)
        return soft is not None and target == soft.required
    if act == Action.LAUNCH:
        if target != chosen:
            return False
        if target == ModuleName.CLEANING:
            return bool(decision.instruction.problems_to_fix)
        if target == ModuleName.LABELING:
            return decision.instruction.labeling_task is not None
        return True
    return False