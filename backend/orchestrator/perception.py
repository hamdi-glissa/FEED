"""Couche 1 — Perception : lit le profil, ne décide rien.

Entrée : un Profile (indicateurs bruts + problèmes détectés par le moteur de profilage).
Sortie : une vue structurée (`perceive`) et un vecteur de features pour le classifieur
(`extract_features`). Tout indicateur absent vaut None / NaN : aucune exception si un
modèle (auto-encodeur, CNN bruit / flou) n'a pas encore produit sa mesure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.contract import PROBLEM_TO_MODULE, ModuleName, Problem, ProblemType, Profile

NAN = float("nan")

# Noms possibles des indicateurs produits par les modèles ONNX (taux entre 0 et 1).
# À ajuster ICI si le profilage utilise d'autres clés : rien d'autre à modifier.
MODEL_INDICATOR_KEYS = {
    "anomaly_rate": ("anomaly_rate", "anomalies_rate", "n_anomalies_rate"),
    "noise_rate": ("noise_rate", "noisy_rate", "noise_ratio"),
    "blur_rate": ("blur_rate", "blurry_rate", "blur_ratio"),
}

# Entrées du classifieur (ordre fixe). NaN accepté : les arbres scikit-learn (>= 1.4)
# gèrent les valeurs manquantes nativement.
FEATURE_NAMES = [
    "log10_n_rows",
    "n_columns",
    "missing_rate_total",
    "max_column_missing_rate",
    "exact_dup_rate",
    "approx_dup_rate",
    "encoding_not_utf8",
    "n_format_columns",
    "anomaly_rate",
    "has_labels",
    "class_ratio",
    "n_classes",
]


# --------------------------------------------------------------------------
# Lectures simples sur les problèmes détectés
# --------------------------------------------------------------------------
def problems_for(profile: Profile, module: ModuleName) -> list[Problem]:
    """Problèmes détectés que ce module sait corriger."""
    return problems_in(profile.problems, module)


def problems_in(problems: list[Problem], module: ModuleName) -> list[Problem]:
    return [p for p in problems if PROBLEM_TO_MODULE[p.type] == module]


def has_problem(profile: Profile, problem_type: ProblemType) -> bool:
    return any(p.type == problem_type for p in profile.problems)


def made_progress(before: list[Problem], after: list[Problem]) -> bool:
    """Vrai si moins de types de problèmes ou moins d'éléments touchés qu'avant."""
    b = {p.type: p.count for p in before}
    a = {p.type: p.count for p in after}
    return len(a) < len(b) or sum(a.values()) < sum(b.values())


# --------------------------------------------------------------------------
# Lecture tolérante des indicateurs
# --------------------------------------------------------------------------
def _num(value: Any) -> Optional[float]:
    """Nombre fini ou None (absent, texte, NaN, booléen non numérique...)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _first(ind: dict, keys: tuple[str, ...]) -> Optional[float]:
    for k in keys:
        x = _num(ind.get(k))
        if x is not None:
            return x
    return None


def _rate(count: Any, total: Optional[float]) -> Optional[float]:
    c = _num(count)
    return c / total if c is not None and total else None


@dataclass
class Perception:
    """Ce que l'orchestrateur « voit » d'un jeu de données."""
    kind: str                                   # "csv" | "images" | "unknown"
    n_items: Optional[int] = None               # lignes ou images
    n_columns: Optional[int] = None
    is_small: Optional[bool] = None
    is_sampled: bool = False
    has_labels: Optional[bool] = None
    class_ratio: Optional[float] = None         # minoritaire / majoritaire
    n_classes: Optional[int] = None
    missing_rate: Optional[float] = None
    max_column_missing_rate: Optional[float] = None
    exact_dup_rate: Optional[float] = None
    approx_dup_rate: Optional[float] = None
    encoding_ok: Optional[bool] = None
    n_format_columns: Optional[int] = None
    anomaly_rate: Optional[float] = None        # auto-encodeur (CSV)
    noise_rate: Optional[float] = None          # CNN bruit (images)
    blur_rate: Optional[float] = None           # CNN flou (images)
    problem_types: set = field(default_factory=set)
    cleaning_problems: list = field(default_factory=list)
    labeling_problems: list = field(default_factory=list)
    missing_indicators: list = field(default_factory=list)  # mesures attendues mais absentes

    @property
    def is_dirty(self) -> bool:
        return bool(self.cleaning_problems)


def perceive(profile: Profile) -> Perception:
    ind = profile.indicators or {}
    kind = "csv" if "n_rows" in ind else "images" if "n_images" in ind else "unknown"
    p = Perception(kind=kind, is_sampled=profile.is_sampled,
                   problem_types={x.type for x in profile.problems},
                   cleaning_problems=problems_for(profile, ModuleName.CLEANING),
                   labeling_problems=problems_for(profile, ModuleName.LABELING))

    n = _num(ind.get("n_rows" if kind == "csv" else "n_images"))
    p.n_items = int(n) if n is not None else None
    n_an = _num(ind.get("n_rows_analyzed" if kind == "csv" else "n_images_analyzed")) or n
    if "is_small" in ind:
        p.is_small = bool(ind["is_small"])
    if "has_labels" in ind:
        p.has_labels = bool(ind["has_labels"])

    balance = ind.get("class_balance")
    if isinstance(balance, dict):
        p.class_ratio = _num(balance.get("ratio"))
        counts = balance.get("counts")
        p.n_classes = len(counts) if isinstance(counts, dict) else None

    if kind == "csv":
        k = _num(ind.get("n_columns"))
        p.n_columns = int(k) if k is not None else None
        p.missing_rate = _num(ind.get("missing_rate_total"))
        per_col = ind.get("missing_rate_per_column")
        if isinstance(per_col, dict):
            vals = [v for v in map(_num, per_col.values()) if v is not None]
            p.max_column_missing_rate = max(vals) if vals else None
        p.exact_dup_rate = _rate(ind.get("n_exact_duplicates"), n_an)
        p.approx_dup_rate = _rate(ind.get("n_approx_duplicates"), n_an)
        enc = ind.get("encoding")
        if enc:
            p.encoding_ok = str(enc).lower().startswith(("utf", "ascii"))
        notes = ind.get("parsing_notes")
        if isinstance(notes, dict):
            cols = (set(notes.get("columns_with_unit_or_percent") or [])
                    | set(notes.get("columns_with_spelling_variants") or []))
            p.n_format_columns = len(cols)

    p.anomaly_rate = _first(ind, MODEL_INDICATOR_KEYS["anomaly_rate"])
    p.noise_rate = _first(ind, MODEL_INDICATOR_KEYS["noise_rate"])
    p.blur_rate = _first(ind, MODEL_INDICATOR_KEYS["blur_rate"])
    expected = ["anomaly_rate"] if kind == "csv" else ["noise_rate", "blur_rate"] if kind == "images" else []
    p.missing_indicators = [name for name in expected if getattr(p, name) is None]
    return p


def extract_features(profile: Profile) -> Optional[dict[str, float]]:
    """Perception -> entrées du classifieur. None si ce n'est pas un profil CSV
    (le classifieur n'est entraîné que sur des CSV ; pour les images, les règles décident)."""
    p = perceive(profile)
    if p.kind != "csv":
        return None
    f = lambda v: NAN if v is None else float(v)  # noqa: E731
    return {
        "log10_n_rows": math.log10(p.n_items) if p.n_items else NAN,
        "n_columns": f(p.n_columns),
        "missing_rate_total": f(p.missing_rate),
        "max_column_missing_rate": f(p.max_column_missing_rate),
        "exact_dup_rate": f(p.exact_dup_rate),
        "approx_dup_rate": f(p.approx_dup_rate),
        "encoding_not_utf8": NAN if p.encoding_ok is None else float(not p.encoding_ok),
        "n_format_columns": f(p.n_format_columns),
        "anomaly_rate": f(p.anomaly_rate),
        "has_labels": NAN if p.has_labels is None else float(p.has_labels),
        "class_ratio": f(p.class_ratio),
        "n_classes": f(p.n_classes),
    }