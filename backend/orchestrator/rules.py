"""Couche 2 — Garde-fous : règles dures qui retirent les actions absurdes.

Bloquantes    : aucun contournement possible. Aucune fonction de ce fichier n'accepte
                d'option « forcer » ; ni l'utilisateur ni le classifieur ne les lèvent.
Consultatives : simple suggestion ; l'utilisateur accepte ou ignore (la mémorisation du
                refus est gérée par l'état du pipeline, pas ici).

Toutes les règles sont dans RULES : en ajouter une = ajouter une ligne.
Ce fichier lit le profil (via perception), ne lance rien et ne décide pas du reste.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from backend.contract import ModuleName, ProblemType, Profile
from backend.orchestrator.perception import has_problem, problems_for

BLOCKING = "blocking"
CONSULTATIVE = "consultative"


@dataclass(frozen=True)
class Rule:
    name: str                                   # apparaît dans la trace de décision
    kind: str                                   # BLOCKING | CONSULTATIVE
    applies_to: frozenset                       # modules choisis concernés
    required: ModuleName                        # module à passer avant
    triggered: Callable[[Profile], bool]        # condition sur le profil
    reason: str                                 # explication courte (trace)


RULES: list[Rule] = [
    Rule(
        name="R1_donnees_sales_avant_etiquetage_ou_fouille",
        kind=BLOCKING,
        applies_to=frozenset({ModuleName.LABELING, ModuleName.MINING}),
        required=ModuleName.CLEANING,
        triggered=lambda p: bool(problems_for(p, ModuleName.CLEANING)),
        reason="données non propres : pas d'étiquetage, d'équilibrage ni de fouille",
    ),
    Rule(
        name="R2_desequilibre_avant_fouille",
        kind=CONSULTATIVE,
        applies_to=frozenset({ModuleName.MINING}),
        required=ModuleName.LABELING,
        triggered=lambda p: has_problem(p, ProblemType.CLASS_IMBALANCE),
        reason="classes déséquilibrées : l'équilibrage améliore la fouille",
    ),
]


def triggered_rules(chosen: ModuleName, profile: Profile, kind: Optional[str] = None) -> list[Rule]:
    """Règles qui se déclenchent pour ce module choisi et ce profil (ordre de RULES)."""
    return [r for r in RULES
            if (kind is None or r.kind == kind)
            and chosen in r.applies_to and r.triggered(profile)]


# --------------------------------------------------------------------------
# Bloquantes
# --------------------------------------------------------------------------
def blocking_rule(chosen: ModuleName, profile: Profile) -> Optional[Rule]:
    """Première règle bloquante déclenchée, sinon None."""
    hits = triggered_rules(chosen, profile, BLOCKING)
    return hits[0] if hits else None


def blocking_prerequisite(chosen: ModuleName, profile: Profile) -> Optional[ModuleName]:
    """Module à passer OBLIGATOIREMENT avant le module choisi, sinon None."""
    rule = blocking_rule(chosen, profile)
    return rule.required if rule else None


def allowed_modules(profile: Profile) -> set[ModuleName]:
    """Modules qui peuvent être lancés TOUT DE SUITE sur ce profil (dérivé des règles bloquantes).

    C'est la liste dans laquelle le classifieur aura le droit de choisir.
    """
    return {m for m in ModuleName if blocking_rule(m, profile) is None}


# --------------------------------------------------------------------------
# Consultatives
# --------------------------------------------------------------------------
def consultative_rule(chosen: ModuleName, profile: Profile) -> Optional[Rule]:
    """Première règle consultative déclenchée, sinon None."""
    hits = triggered_rules(chosen, profile, CONSULTATIVE)
    return hits[0] if hits else None


def consultative_suggestion(chosen: ModuleName, profile: Profile) -> Optional[ModuleName]:
    """Module suggéré (refusable) avant le module choisi, sinon None."""
    rule = consultative_rule(chosen, profile)
    return rule.required if rule else None