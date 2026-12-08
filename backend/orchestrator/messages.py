"""Messages affichés à l'utilisateur : français simple pour un débutant, textes préfabriqués
(pas de LLM : le LLM explique ailleurs, il ne décide jamais).

Réclamation (redirection obligatoire) = 4 parties :
  1. ce que l'utilisateur a choisi et pourquoi ce n'est pas possible tout de suite ;
  2. la liste précise de ce qui ne va pas (construite à partir de Problem.detail) ;
  3. le parcours proposé  « Nettoyage → Fouille » ;
  4. la garantie qu'on revient ensuite au module souhaité.
"""
from __future__ import annotations

from backend.contract import ModuleName, Problem, ProblemType

MODULE_LABELS = {
    ModuleName.CLEANING: "Nettoyage",
    ModuleName.ANALYSIS: "Analyse",
    ModuleName.LABELING: "Étiquetage & Augmentation",
    ModuleName.MINING: "Fouille",
}

PROBLEM_LABELS = {
    ProblemType.ENCODING: "Accents ou caractères mal lus (problème d'encodage)",
    ProblemType.FORMAT: "Formats incohérents (unités, %, majuscules ou espaces)",
    ProblemType.MISSING_VALUES: "Valeurs manquantes",
    ProblemType.DUPLICATES: "Lignes en double",
    ProblemType.CONSTRAINT_VIOLATION: "Valeurs impossibles (par exemple un âge négatif)",
    ProblemType.ANOMALIES: "Valeurs aberrantes",
    ProblemType.CORRUPTED_FILES: "Fichiers corrompus",
    ProblemType.LOW_RESOLUTION: "Images trop petites",
    ProblemType.NOISE: "Images bruitées",
    ProblemType.BLUR: "Images floues",
    ProblemType.NEAR_DUPLICATES: "Images quasi identiques",
    ProblemType.CLASS_IMBALANCE: "Classes déséquilibrées",
    ProblemType.UNLABELED: "Données sans étiquettes",
    ProblemType.SMALL_DATASET: "Jeu de données très petit",
}

# Unité du compteur « count » ; absent = le nombre n'est pas parlant, on ne l'affiche pas.
COUNT_UNITS = {
    ProblemType.FORMAT: "colonne(s)",
    ProblemType.MISSING_VALUES: "cellule(s) vide(s)",
    ProblemType.DUPLICATES: "ligne(s) en double",
    ProblemType.CONSTRAINT_VIOLATION: "valeur(s) impossible(s)",
    ProblemType.ANOMALIES: "valeur(s) aberrante(s)",
    ProblemType.CORRUPTED_FILES: "fichier(s)",
    ProblemType.LOW_RESOLUTION: "image(s)",
    ProblemType.NOISE: "image(s)",
    ProblemType.BLUR: "image(s)",
    ProblemType.NEAR_DUPLICATES: "image(s)",
}

# Pourquoi le module souhaité ne peut pas passer en premier (selon le module choisi).
REASONS = {
    ModuleName.LABELING: ("l'étiquetage et l'équilibrage créent ou dupliquent des données : "
                          "sur des données qui ne sont pas propres, ils copieraient aussi les erreurs"),
    ModuleName.MINING: ("la fouille (corrélations, regroupements, détection d'anomalies) "
                        "donnerait des résultats faussés sur des données qui ne sont pas propres"),
}
DEFAULT_REASON = "ce module a besoin de données propres pour donner un résultat fiable"

MAX_PROBLEMS_LISTED = 8
MAX_WHERE_LISTED = 5


def module_label(module: ModuleName) -> str:
    return MODULE_LABELS[module]


def problem_line(p: Problem) -> str:
    """Une ligne lisible : ce qui ne va pas, combien, où, et le détail du profilage."""
    line = f"- {PROBLEM_LABELS[p.type]}"
    unit = COUNT_UNITS.get(p.type)
    if unit and p.count:
        line += f" : {p.count} {unit}"
    if p.detail:
        line += f" ({p.detail})"
    if p.where:
        shown = ", ".join(str(w) for w in p.where[:MAX_WHERE_LISTED])
        more = len(p.where) - MAX_WHERE_LISTED
        line += f" — concerné : {shown}" + (f" et {more} autre(s)" if more > 0 else "")
    return line


def problem_lines(problems: list[Problem]) -> str:
    lines = [problem_line(p) for p in problems[:MAX_PROBLEMS_LISTED]]
    hidden = len(problems) - MAX_PROBLEMS_LISTED
    if hidden > 0:
        lines.append(f"- … et {hidden} autre(s) problème(s)")
    return "\n".join(lines)


def guidance_path(required: ModuleName, chosen: ModuleName) -> str:
    return f"{module_label(required)} → {module_label(chosen)}"


def redirect(chosen: ModuleName, required: ModuleName, problems: list[Problem]) -> str:
    """Réclamation + guidage : obligatoire (aucun contournement), puis retour au module souhaité."""
    reason = REASONS.get(chosen, DEFAULT_REASON)
    n = len(problems)
    return (
        f"Vous avez choisi « {module_label(chosen)} », mais vos données ne sont pas prêtes pour cela : "
        f"{reason}.\n\n"
        f"Ce qui ne va pas ({n} point{'s' if n > 1 else ''}) :\n{problem_lines(problems)}\n\n"
        f"Étape obligatoire : « {module_label(required)} », qui corrigera uniquement ces points.\n"
        f"Parcours : {guidance_path(required, chosen)}. "
        f"Dès que c'est fait, nous vérifions vos données et vous revenez à « {module_label(chosen)} »."
    )


# --------------------------------------------------------------------------
# Après exécution d'un module (validation par re-profilage)
# --------------------------------------------------------------------------
def _labels(types) -> str:
    return ", ".join(PROBLEM_LABELS[t].split(" (")[0].lower() for t in types)


def validated(module: ModuleName, fixed_types, remaining: list[Problem], next_module: ModuleName) -> str:
    done = f" a corrigé : {_labels(fixed_types)}." if fixed_types else " est terminé."
    if remaining:
        return (f"« {module_label(module)} »{done}\nIl reste des points à traiter :\n"
                f"{problem_lines(remaining)}\nNous relançons « {module_label(module)} » sur ce qui reste.")
    return f"« {module_label(module)} »{done} Nous avons vérifié vos données. Retour à « {module_label(next_module)} »."


def finished(chosen: ModuleName, fixed_types=()) -> str:
    done = f" Corrigé : {_labels(fixed_types)}." if fixed_types else ""
    return f"« {module_label(chosen)} » est terminé et vos données ont été vérifiées.{done} Voici les résultats."


def module_failed(module: ModuleName, reason: str) -> str:
    return (f"Le module « {module_label(module)} » a échoué : {reason}. "
            "Nous nous arrêtons ici ; vos données d'origine ne sont pas considérées comme traitées.")


def no_progress(module: ModuleName, remaining: list[Problem]) -> str:
    return (f"« {module_label(module)} » n'a pas amélioré vos données. Il reste :\n{problem_lines(remaining)}\n"
            "Nous nous arrêtons ici pour éviter de tourner en rond.")


def suggestion_skipped(module: ModuleName, chosen: ModuleName, reason: str) -> str:
    return (f"Le conseil « {module_label(module)} » n'a pas pu être appliqué ({reason}). "
            f"Il était facultatif : nous continuons vers « {module_label(chosen)} ».")


# --------------------------------------------------------------------------
# Suggestion consultative (facultative : accepter ou ignorer)
# --------------------------------------------------------------------------
SUGGESTION_REASONS = {
    ProblemType.CLASS_IMBALANCE: ("une classe domine largement les autres : les résultats risquent de ne "
                                  "refléter que cette classe et de passer à côté des autres"),
    ProblemType.SMALL_DATASET: "un très petit jeu de données donne des résultats peu stables",
}


def suggestion(chosen: ModuleName, suggested: ModuleName, problems: list[Problem]) -> str:
    """Conseil facultatif : pourquoi, ce qui a été constaté, et les deux choix possibles."""
    reasons = list(dict.fromkeys(SUGGESTION_REASONS[p.type] for p in problems if p.type in SUGGESTION_REASONS))
    why = " ; ".join(reasons) or "cela améliore la fiabilité du résultat"
    return (
        f"Conseil avant « {module_label(chosen)} » (facultatif) : passer d'abord par « {module_label(suggested)} ».\n\n"
        f"Pourquoi : {why}.\n"
        f"Ce que nous avons constaté :\n{problem_lines(problems)}\n\n"
        f"Accepter : « {module_label(suggested)} » équilibre vos données, puis nous revenons à « {module_label(chosen)} ».\n"
        f"Ignorer : nous lançons directement « {module_label(chosen)} » avec vos données telles quelles."
    )


def suggestion_accepted(suggested: ModuleName, chosen: ModuleName) -> str:
    return (f"Conseil accepté : « {module_label(suggested)} » est lancé, "
            f"puis nous reviendrons à « {module_label(chosen)} ».")


def suggestion_ignored(suggested: ModuleName, chosen: ModuleName) -> str:
    return (f"Conseil ignoré : nous continuons directement avec « {module_label(chosen)} » "
            f"sans passer par « {module_label(suggested)} ».")


def max_iterations(module: ModuleName, limit: int, remaining: list[Problem]) -> str:
    return (f"« {module_label(module)} » a été lancé {limit} fois sans tout corriger. "
            f"Il reste :\n{problem_lines(remaining)}\nNous nous arrêtons ici pour éviter de tourner en rond.")