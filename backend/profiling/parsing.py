"""Parsing partagé (lecture seule).

Utilisé par le moteur de profilage (résultat gardé en mémoire) et par le
module Nettoyage (résultat écrit sur disque). Une seule source de vérité.
"""
from __future__ import annotations

import re
import warnings
from typing import Optional

import pandas as pd

from backend.profiling.common import NUMERIC_THRESHOLD

MISSING_TOKENS = {"", "n/a", "na", "nan", "null", "none", "?", "-", "--"}
ALIASES = {"u.s.": "usa", "u.s.a.": "usa"}  # à enrichir selon les besoins

_CUR = r"[€$£¥]"
_CORE = r"-?\d[\d\s.,\u00a0]*\d|-?\d"  # nombre brut : 1234, 1,234.56, 1.234,56, 1 000, 3,5
_PURE = re.compile(r"^\s*-?\d+(?:\.\d+)?\s*$")  # nombre déjà propre (sans symbole ni séparateur)
_PLAIN = re.compile(rf"^\s*(?:{_CUR}\s*)?({_CORE})\s*(?:{_CUR})?\s*$")
_PERCENT = re.compile(rf"^\s*({_CORE})\s*%\s*$")
_WITH_UNIT = re.compile(rf"^\s*(?:{_CUR}\s*)?({_CORE})\s*(?:[^\W\d_]+|°)\.?\s*$")


def is_missing(value) -> bool:
    """N/A, null, ?, chaîne vide, NaN... comptent comme manquants."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in MISSING_TOKENS


def normalize_text(value) -> str:
    """Casse et espaces unifiés : 'usa ' et 'USA' deviennent identiques."""
    text = " ".join(str(value).strip().lower().split())
    return ALIASES.get(text, text)


def _parse_core(core: str) -> Optional[float]:
    """Lit un nombre brut en devinant séparateurs de milliers et de décimales."""
    s = re.sub(r"[\s\u00a0]", " ", core.strip())
    negative = s.startswith("-")
    s = s.lstrip("-")
    if " " in s:  # espace = séparateur de milliers : 1 000 / 1 234 567,5
        if not re.fullmatch(r"\d{1,3}(?: \d{3})+(?:[.,]\d+)?", s):
            return None
        s = s.replace(" ", "")
    if "," in s and "." in s:  # le dernier des deux est la décimale
        decimal = "," if s.rfind(",") > s.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        s = s.replace(thousands, "").replace(decimal, ".")
    elif "," in s:  # 1,000 / 780,000,000 = milliers ; 3,5 = décimale
        s = s.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+", s) else s.replace(",", ".")
    elif s.count(".") > 1:  # 1.234.567 = milliers, sinon (ex. 2024.01.01) pas un nombre
        if not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
            return None
        s = s.replace(".", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def to_number(value) -> Optional[float]:
    """'20%' -> 0.20 ; '12 kg' -> 12.0 ; '$780,000,000' -> 780000000.0 ; '3,5' -> 3.5 ; sinon None."""
    if is_missing(value):
        return None
    text = str(value).strip()
    m = _PERCENT.match(text)
    if m:
        n = _parse_core(m.group(1))
        return None if n is None else n / 100
    for pattern in (_PLAIN, _WITH_UNIT):
        m = pattern.match(text)
        if m:
            return _parse_core(m.group(1))
    return None


def _try_dates(series: pd.Series) -> Optional[pd.Series]:
    """Colonne de dates si au moins NUMERIC_THRESHOLD des valeurs se lisent comme dates."""
    values = series.dropna().astype(str)
    if values.empty or values.str.contains(r"\d").mean() < NUMERIC_THRESHOLD:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=True)
    return parsed if parsed.notna().sum() / len(values) >= NUMERIC_THRESHOLD else None


def parse_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Retourne (copie interprétée, notes). L'original reste intact.

    notes sert au bandeau d'interprétation de l'EDA et aux détections de format.
    """
    out = df.copy()
    notes: dict = {
        "missing_tokens_found": 0,          # ex. 312 valeurs 'N/A' comptées comme manquantes
        "numeric_columns": [],
        "date_columns": [],
        "text_columns": [],
        "columns_with_unit_or_percent": [],  # ex. '20%', '12 kg' dans une colonne numérique
        "columns_with_spelling_variants": {},  # ex. 'USA' / 'usa ' -> nb de variantes en trop
    }
    for col in df.columns:
        raw = df[col]
        missing = raw.map(is_missing)
        notes["missing_tokens_found"] += int(
            raw.map(lambda v: isinstance(v, str) and v.strip() != "" and is_missing(v)).sum()
        )
        values = raw[~missing]
        if values.empty:
            out[col] = pd.NA
            continue

        # 1) numérique ?
        if values.map(to_number).notna().mean() >= NUMERIC_THRESHOLD:
            notes["numeric_columns"].append(col)
            if not values.map(lambda v: bool(_PURE.match(str(v)))).all():
                notes["columns_with_unit_or_percent"].append(col)
            out[col] = pd.to_numeric(raw.map(to_number), errors="coerce")
            continue

        # 2) date ?
        dates = _try_dates(raw.where(~missing))
        if dates is not None:
            notes["date_columns"].append(col)
            out[col] = dates
            continue

        # 3) texte : casse / espaces unifiés
        notes["text_columns"].append(col)
        normalized = raw.map(lambda v: pd.NA if is_missing(v) else normalize_text(v))
        out[col] = normalized
        n_raw = values.astype(str).str.strip().nunique()
        n_norm = normalized.dropna().nunique()
        if n_norm < n_raw:
            notes["columns_with_spelling_variants"][col] = int(n_raw - n_norm)
    return out, notes