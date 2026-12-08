"""Profil d'un fichier CSV (lecture seule) : indicateurs + détections classiques."""
import codecs
import csv
import re
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd
from charset_normalizer import from_bytes

from backend.contract import DatasetInfo, Problem, ProblemType, Profile
from backend.profiling.common import (MAX_LISTED, MAX_ROWS_FULL, SAMPLE_ROWS, SAMPLE_SEED, SMALL_DATASET_ROWS,
    class_balance, sample_note,)
from backend.profiling.parsing import parse_dataframe

LABEL_NAMES = {"label", "labels", "class", "classe", "target", "y", "categorie", "category"}
NON_NEGATIVE = {"age", "prix", "price", "quantite", "quantity", "salaire", "salary",
                "montant", "amount", "poids", "weight"}
START = {"debut", "start", "begin"}
END = {"fin", "end"}
_MOJIBAKE = re.compile("Ã[\u0080-\u00bf]|Â[\u0080-\u00bf]")  # 'Ã©' à la place de 'é'


def _tokens(name) -> set[str]:
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return set(re.split(r"[^a-z0-9]+", text))


# --------------------------------------------------------------------------
# Lecture
# --------------------------------------------------------------------------
def detect_encoding(path: str, sample_size: int = 200_000) -> tuple[str, bool]:
    """Retourne (encodage pour lire le fichier, fichier UTF-8 propre ?)."""
    with open(path, "rb") as f:
        data = f.read(sample_size)
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(data, final=False)
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        return (best.encoding if best else "latin-1"), False
    return "utf-8-sig", not _MOJIBAKE.search(text)


def _count_rows(path: str) -> int:
    """Nombre de lignes de données (approximatif si des champs contiennent des retours à la ligne)."""
    n = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            n += block.count(b"\n")
    return max(0, n - 1)  # sans l'en-tête


def _read_raw(path: str, encoding: str) -> tuple[pd.DataFrame, int, bool]:
    """Retourne (DataFrame ou échantillon, nombre total de lignes, échantillonné ?).

    Gros fichier : lecture par blocs, chaque bloc est échantillonné au même taux,
    donc la mémoire reste bornée et le fichier n'est jamais chargé en entier.
    """
    with open(path, "r", encoding=encoding, errors="replace", newline="") as f:
        head = f.read(20_000)
    try:
        sep = csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    kwargs = dict(sep=sep, dtype=str, keep_default_na=False, encoding=encoding,
                  encoding_errors="replace", on_bad_lines="skip")
    approx_total = _count_rows(path)
    if approx_total <= MAX_ROWS_FULL:
        df = pd.read_csv(path, **kwargs)
        return df, len(df), False
    frac = SAMPLE_ROWS / approx_total
    parts, seen = [], 0
    for chunk in pd.read_csv(path, chunksize=100_000, **kwargs):
        seen += len(chunk)
        parts.append(chunk.sample(frac=frac, random_state=SAMPLE_SEED + len(parts)))
    return pd.concat(parts, ignore_index=True), seen, True


# --------------------------------------------------------------------------
# Détections
# --------------------------------------------------------------------------
def _find_label_column(df: pd.DataFrame, label_column: Optional[str]) -> Optional[str]:
    if label_column and label_column in df.columns:
        return label_column
    for col in df.columns:
        if str(col).strip().lower() in LABEL_NAMES:
            return col
    return None


def _check_constraints(df: pd.DataFrame, notes: dict, bounds: Optional[dict]) -> list:
    """Retourne une liste de (règle, nb de violations, colonnes concernées)."""
    found = []
    for col in notes["numeric_columns"]:                      # valeur négative interdite
        if _tokens(col) & NON_NEGATIVE:
            n = int((df[col] < 0).sum())
            if n:
                found.append((f"{col} < 0", n, [col]))
    for s in notes["date_columns"]:                           # fin avant début
        for e in notes["date_columns"]:
            if s != e and _tokens(s) & START and _tokens(e) & END:
                n = int((df[e] < df[s]).sum())
                if n:
                    found.append((f"{e} antérieure à {s}", n, [s, e]))
    for col, (lo, hi) in (bounds or {}).items():              # bornes fournies par l'utilisateur
        if col in notes["numeric_columns"]:
            n = 0
            if lo is not None:
                n += int((df[col] < lo).sum())
            if hi is not None:
                n += int((df[col] > hi).sum())
            if n:
                found.append((f"{col} hors de [{lo}, {hi}]", n, [col]))
    return found


# --------------------------------------------------------------------------
# Profil
# --------------------------------------------------------------------------
def profile_csv(info: DatasetInfo, label_column: Optional[str] = None,
                bounds: Optional[dict] = None) -> Profile:
    """bounds (optionnel) : {"age": (0, 120)} -> bornes de valeurs par colonne."""
    encoding, utf8_ok = detect_encoding(info.path)
    raw, n_total, sampled = _read_raw(info.path, encoding)
    if raw.empty:
        return Profile(dataset_id=info.dataset_id, data_version=info.data_version,
                       indicators={"n_rows": 0, "n_columns": int(raw.shape[1])},
                       problems=[Problem(type=ProblemType.SMALL_DATASET, count=0,
                                         detail="fichier vide")])
    df, notes = parse_dataframe(raw)  # vue interprétée, en mémoire
    n_rows, n_cols = df.shape
    problems: list[Problem] = []

    # --- encodage ---
    if not utf8_ok:
        detail = ("caractères mal décodés (double encodage probable)"
                  if encoding.startswith("utf-8") else f"fichier encodé en {encoding}, pas en UTF-8")
        problems.append(Problem(type=ProblemType.ENCODING, count=1, detail=detail))

    # --- format (unités, %, variantes de casse) ---
    fmt_cols = sorted(set(notes["columns_with_unit_or_percent"])
                      | set(notes["columns_with_spelling_variants"]))
    if fmt_cols:
        problems.append(Problem(
            type=ProblemType.FORMAT, count=len(fmt_cols), where=fmt_cols[:MAX_LISTED],
            detail="unités ou % dans des colonnes numériques, variantes de casse ou d'espaces"))

    # --- valeurs manquantes ---
    missing = df.isna()
    missing_per_col = {str(c): round(float(r), 4) for c, r in missing.mean().items()}
    n_missing = int(missing.sum().sum())
    if n_missing:
        problems.append(Problem(
            type=ProblemType.MISSING_VALUES, count=n_missing,
            where=[c for c, r in missing_per_col.items() if r > 0][:MAX_LISTED],
            detail=f"{notes['missing_tokens_found']} valeurs de type N/A, null ou ? interprétées comme manquantes"))

    # --- doublons : exacts (texte brut) + approchés (identiques après parsing) ---
    n_exact = int(raw.duplicated().sum())
    n_all = int(df.duplicated().sum())
    n_approx = max(0, n_all - n_exact)
    if n_all:
        problems.append(Problem(type=ProblemType.DUPLICATES, count=n_all,
                                detail=f"{n_exact} exacts, {n_approx} approchés"))

    # --- contraintes logiques ---
    violations = _check_constraints(df, notes, bounds)
    if violations:
        problems.append(Problem(
            type=ProblemType.CONSTRAINT_VIOLATION,
            count=sum(n for _, n, _ in violations),
            where=sorted({c for _, _, cols in violations for c in cols})[:MAX_LISTED],
            detail="; ".join(f"{rule} ({n})" for rule, n, _ in violations)))

    # --- étiquettes et déséquilibre ---
    label_col = _find_label_column(df, label_column)
    balance = None
    if label_col is None:
        problems.append(Problem(type=ProblemType.UNLABELED,
                                detail="aucune colonne d'étiquette trouvée"))
    else:
        balance = class_balance(df[label_col].dropna())
        if balance["is_imbalanced"]:
            problems.append(Problem(
                type=ProblemType.CLASS_IMBALANCE, count=min(balance["counts"].values()),
                where=[str(label_col)],
                detail=f"ratio minoritaire / majoritaire = {balance['ratio']}"))

       # --- taille du jeu ---
    if n_total < SMALL_DATASET_ROWS:
        problems.append(Problem(type=ProblemType.SMALL_DATASET, count=n_total))

    # --- échantillonnage : les comptages portent sur l'échantillon, on le dit ---
    if sampled:
        note = sample_note(n_rows, n_total)
        for p in problems:
            if p.type == ProblemType.DUPLICATES:  # doublons trouvés = minimum réel
                p.detail = "au moins " + p.detail
            p.detail = f"{p.detail} {note}".strip()

    # TODO (étape modèle) : ANOMALIES via l'auto-encodeur

    indicators = {
        "n_rows": n_total,
        "n_rows_analyzed": n_rows,
        "n_columns": n_cols,
        "encoding": encoding,
        "missing_rate_per_column": missing_per_col,
        "missing_rate_total": round(float(missing.mean().mean()), 4),
        "n_exact_duplicates": n_exact,
        "n_approx_duplicates": n_approx,
        "label_column": None if label_col is None else str(label_col),
        "has_labels": label_col is not None,
        "class_balance": balance,
        "is_small": n_total < SMALL_DATASET_ROWS,
        "parsing_notes": notes,  # pour le bandeau d'interprétation de l'EDA
    }
    return Profile(dataset_id=info.dataset_id, data_version=info.data_version,
                   is_sampled=sampled, indicators=indicators, problems=problems)