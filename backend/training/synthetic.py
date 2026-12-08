"""Jeu d'entraînement : jeux PROPRES dégradés avec des défauts connus.

Principe
  1. on part d'un jeu propre (id unique, aucune valeur manquante, aucun doublon, étiquettes) ;
  2. on injecte des défauts d'intensité connue, seuls ou combinés ;
  3. l'ÉTIQUETTE vient de ce qui a été injecté (`Injection.truth`), jamais des règles ;
  4. les FEATURES sont lues par le vrai moteur de profilage (profile_csv + perception),
     exactement comme en production.

Étiquette (cible) :  cleaning  si un défaut de nettoyage significatif  (voir TRUTH)
                     labeling  sinon, si défaut d'étiquetage / équilibrage significatif
                     ready     sinon

Limites assumées (à citer dans le rapport)
  - constraint_violation, double encodage, anomalies, bruit, flou : non injectés (aucune trace
    dans les indicateurs CSV actuels). Ils restent couverts par les règles bloquantes, que le
    classifieur ne peut pas lever.
  - les seuils « significatif » (TRUTH) sont un choix du projet ; les cas proches des seuils
    sont marqués « limite » pour les évaluer à part.

Utilisation :  python -m backend.training.synthetic --n-bases 300 --variants 4 --seed 1 \
                   --out data/working/training/train.csv
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn import datasets as skd

from backend.contract import DatasetInfo, DatasetType
from backend.orchestrator import perception
from backend.orchestrator.decision import (
    NEED_CLEANING, NEED_LABELING, NEED_READY, baseline_label,
)
from backend.profiling.common import class_balance
from backend.profiling.csv_profile import profile_csv

# « Défaut significatif ». Le profilage signale dès la 1re valeur manquante ; ici on exige
# 1 % de cellules (ou de lignes) touchées pour dire que le jeu a VRAIMENT besoin de nettoyage.
TRUTH = {"missing_rate": 0.01, "dup_rate": 0.01, "imbalance_ratio": 0.3, "small_rows": 500}

VILLES = ["Genève", "Zürich", "São Paulo", "Orléans", "Malmö", "Kraków", "Köln", "Málaga"]
MISSING_TOKENS = ["", "N/A", "null", "?", "NA"]

TRAIN_FAMILIES = ["classif", "blobs"]
TEST_FAMILIES = ["classif", "blobs", "iris", "wine", "breast_cancer", "moons"]  # + familles inédites

MODES = ["clean", "cleaning", "labeling", "multi", "marginal"]
MODE_PROBS = [0.25, 0.25, 0.2, 0.18, 0.12]


# ---------------------------------------------------------------------------
# 1. Jeux propres
# ---------------------------------------------------------------------------
def make_clean_base(family: str, rng: np.random.Generator) -> pd.DataFrame:
    seed = int(rng.integers(1 << 30))
    if family == "classif":
        n = int(np.exp(rng.uniform(np.log(700), np.log(4000))))
        k, nf = int(rng.integers(2, 5)), int(rng.integers(4, 11))
        X, y = skd.make_classification(n_samples=n, n_features=nf, n_informative=max(2, nf // 2),
                                       n_redundant=0, n_classes=k, n_clusters_per_class=1,
                                       random_state=seed)
    elif family == "blobs":
        n = int(np.exp(rng.uniform(np.log(700), np.log(4000))))
        X, y = skd.make_blobs(n_samples=n, n_features=int(rng.integers(3, 9)),
                              centers=int(rng.integers(2, 5)), random_state=seed)
    elif family == "moons":
        X, y = skd.make_moons(n_samples=int(rng.integers(700, 2500)), noise=0.2, random_state=seed)
    else:  # vrais jeux (petits) : familles inédites au test
        real = {"iris": skd.load_iris, "wine": skd.load_wine, "breast_cancer": skd.load_breast_cancer}
        data = real[family]()
        X, y = data.data, data.target
        keep = rng.permutation(len(y))[: int(rng.integers(int(len(y) * 0.7), len(y) + 1))]
        X, y = X[keep], y[keep]
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).round(4)
    df.insert(0, "id", np.arange(1, len(df) + 1))                       # lignes toutes distinctes
    df["ville"] = rng.choice(VILLES, size=len(df))                      # texte accentué
    df["label"] = [f"classe_{c}" for c in y]
    return df


# ---------------------------------------------------------------------------
# 2. Vérité par construction
# ---------------------------------------------------------------------------
@dataclass
class Injection:
    family: str
    group: int
    mode: str
    missing_rate: float = 0.0               # part de cellules rendues manquantes
    dup_rate: float = 0.0                   # part de lignes dupliquées
    n_format_cols: int = 0
    latin1: bool = False
    unlabeled: bool = False
    class_ratio: Optional[float] = None     # ratio minoritaire / majoritaire final
    n_rows: int = 0

    def cleaning_defects(self) -> list[str]:
        out = []
        if self.missing_rate >= TRUTH["missing_rate"]:
            out.append("missing")
        if self.dup_rate >= TRUTH["dup_rate"]:
            out.append("duplicates")
        if self.n_format_cols > 0:
            out.append("format")
        if self.latin1:
            out.append("encoding")
        return out

    def labeling_defects(self) -> list[str]:
        out = []
        if self.unlabeled:
            out.append("unlabeled")
        if self.class_ratio is not None and self.class_ratio < TRUTH["imbalance_ratio"]:
            out.append("imbalance")
        if self.n_rows < TRUTH["small_rows"]:
            out.append("small")
        return out

    def truth(self) -> str:
        if self.cleaning_defects():
            return NEED_CLEANING
        if self.labeling_defects():
            return NEED_LABELING
        return NEED_READY

    def near_threshold(self) -> bool:
        def near(v, t):
            return v > 0 and t / 2 <= v <= t * 2
        return (near(self.missing_rate, TRUTH["missing_rate"])
                or near(self.dup_rate, TRUTH["dup_rate"])
                or (self.class_ratio is not None and 0.2 <= self.class_ratio <= 0.45)
                or 350 <= self.n_rows <= 700)

    def scenario(self) -> str:
        n = len(self.cleaning_defects()) + len(self.labeling_defects())
        if n >= 2:
            return "multiple"
        if self.near_threshold():
            return "limite"
        return "simple" if n == 1 else "propre"


# ---------------------------------------------------------------------------
# 3. Dégradations
# ---------------------------------------------------------------------------
def _logu(rng, lo, hi) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _plan(mode: str, rng: np.random.Generator) -> dict:
    """Quels défauts, avec quelle intensité. Toujours un peu de bruit négligeable possible."""
    plan: dict = {}
    if rng.random() < 0.3:
        plan["missing"] = _logu(rng, 0.0005, 0.006)         # négligeable
    if rng.random() < 0.3:
        plan["duplicates"] = _logu(rng, 0.0005, 0.006)
    pool_c, pool_l = ["missing", "duplicates", "format", "encoding"], ["imbalance", "small", "unlabeled"]

    def significant(name):
        plan[name] = {"missing": _logu(rng, 0.01, 0.3), "duplicates": _logu(rng, 0.01, 0.2),
                      "format": int(rng.integers(1, 4)), "encoding": True,
                      "imbalance": float(rng.uniform(0.05, 0.28)),
                      "small": int(rng.integers(60, 480)), "unlabeled": True}[name]

    if mode == "cleaning":
        significant(str(rng.choice(pool_c)))
    elif mode == "labeling":
        significant(str(rng.choice(pool_l)))
    elif mode == "multi":
        for name in rng.choice(pool_c + pool_l, size=int(rng.integers(2, 5)), replace=False):
            significant(str(name))
    elif mode == "marginal":
        name = str(rng.choice(["missing", "duplicates", "imbalance", "small"]))
        plan[name] = {"missing": _logu(rng, 0.005, 0.02), "duplicates": _logu(rng, 0.005, 0.02),
                      "imbalance": float(rng.uniform(0.22, 0.4)),
                      "small": int(rng.integers(400, 650))}[name]
    return plan


def degrade(clean: pd.DataFrame, family: str, group: int, rng: np.random.Generator,
            mode: Optional[str] = None) -> tuple[pd.DataFrame, Injection]:
    mode = mode or str(rng.choice(MODES, p=MODE_PROBS))
    plan = _plan(mode, rng)
    df = clean.copy()
    inj = Injection(family=family, group=group, mode=mode)
    seed = lambda: int(rng.integers(1 << 30))  # noqa: E731

    # --- étiquettes : déséquilibre, petite taille ---
    if "imbalance" in plan:
        counts = df["label"].value_counts()
        major = counts.max()
        parts = []
        for cls, c in counts.items():
            target = major if c == major else max(3, int(major * plan["imbalance"] * rng.uniform(1.0, 1.5)))
            parts.append(df[df["label"] == cls].sample(n=min(c, target), random_state=seed()))
        df = pd.concat(parts)
    if "small" in plan and len(df) > plan["small"]:
        df = df.sample(n=plan["small"], random_state=seed())
    df = df.reset_index(drop=True)
    inj.class_ratio = class_balance(df["label"])["ratio"]
    if "unlabeled" in plan:
        df, inj.unlabeled, inj.class_ratio = df.drop(columns=["label"]), True, None

    # --- format : unités / % dans des colonnes numériques, ou variantes de casse ---
    df = df.astype(object)
    if "format" in plan:
        if rng.random() < 0.6:
            cols = [c for c in df.columns if c.startswith("f")]
            chosen = list(rng.choice(cols, size=min(len(cols), plan["format"]), replace=False))
            unit = str(rng.choice([" kg", " %", "%"]))
            for c in chosen:
                df[c] = [f"{v}{unit}" for v in df[c]]
            inj.n_format_cols = len(chosen)
        else:
            mask = rng.random(len(df)) < 0.4
            df.loc[mask, "ville"] = [str(v).upper() + " " for v in df.loc[mask, "ville"]]
            inj.n_format_cols = 1

    # --- valeurs manquantes (jamais sur id / label) ---
    if "missing" in plan:
        cols = [c for c in df.columns if c not in ("id", "label")]
        n_cells = len(df) * len(cols)
        k = max(1, int(n_cells * plan["missing"]))
        for cell in rng.choice(n_cells, size=k, replace=False):
            df.iat[int(cell // len(cols)), df.columns.get_loc(cols[int(cell % len(cols))])] = \
                MISSING_TOKENS[int(rng.integers(len(MISSING_TOKENS)))]

    # --- doublons exacts : EN DERNIER, pour que les copies restent identiques à l'original ---
    if "duplicates" in plan:
        k = max(1, int(len(df) * plan["duplicates"]))
        df = pd.concat([df, df.sample(n=k, replace=True, random_state=seed())], ignore_index=True)
        inj.dup_rate = k / len(df)
    inj.n_rows = len(df)
    # taux de manquants réel, mesuré sur le fichier final (les copies de doublons en contiennent aussi)
    value_cols = [c for c in df.columns if c not in ("id", "label")]
    inj.missing_rate = float(df[value_cols].isin(MISSING_TOKENS).to_numpy().mean())

    inj.latin1 = bool(plan.get("encoding"))
    return df, inj


# ---------------------------------------------------------------------------
# 4. Jeu complet : dégradation -> écriture CSV -> VRAI profilage -> features
# ---------------------------------------------------------------------------
def build_rows(n_bases: int, variants: int, families: list[str], seed: int,
               workdir: Optional[Path] = None, progress: bool = False) -> pd.DataFrame:
    """n_bases jeux propres x `variants` dégradations. Une ligne = un jeu dégradé.

    `group` identifie le jeu propre d'origine : à utiliser pour ne jamais séparer
    deux variantes d'un même jeu entre entraînement et validation.
    """
    rng = np.random.default_rng(seed)
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="synth_"))
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for g in range(n_bases):
            family = families[g % len(families)]
            clean = make_clean_base(family, rng)
            for v in range(variants):
                df, inj = degrade(clean, family, g, rng)
                path = tmp / f"s{seed}_{g}_{v}.csv"
                df.to_csv(path, index=False, encoding="latin-1" if inj.latin1 else "utf-8")
                info = DatasetInfo(dataset_id=f"s{seed}_{g}_{v}", user_id="synthetic",
                                   name=path.name, type=DatasetType.CSV, path=str(path))
                profile = profile_csv(info)
                rows.append({
                    **perception.extract_features(profile),
                    "truth": inj.truth(),
                    "baseline": baseline_label(profile),
                    "scenario": inj.scenario(),
                    "mode": inj.mode,
                    "family": family,
                    "seen_family": family in TRAIN_FAMILIES,
                    "group": f"{seed}_{g}",
                    "defects": "+".join(inj.cleaning_defects() + inj.labeling_defects()) or "-",
                    "injected_missing_rate": inj.missing_rate,
                    "injected_dup_rate": inj.dup_rate,
                    "profile_problems": "+".join(sorted(p.type.value for p in profile.problems)) or "-",
                })
                path.unlink(missing_ok=True)
            if progress and (g + 1) % 25 == 0:
                print(f"  {g + 1}/{n_bases} jeux propres traités", flush=True)
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> str:
    lines = [f"{len(df)} jeux dégradés issus de {df['group'].nunique()} jeux propres",
             "classes (vérité) :", df["truth"].value_counts().to_string(),
             "scénarios :", df["scenario"].value_counts().to_string(),
             "accord baseline / vérité : "
             f"{(df['truth'] == df['baseline']).mean():.1%}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n-bases", type=int, default=300)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--families", nargs="+", default=TRAIN_FAMILIES,
                    help=f"parmi {TEST_FAMILIES} (iris, wine, breast_cancer, moons : réservés au test)")
    ap.add_argument("--out", default="data/working/training/train.csv")
    args = ap.parse_args()
    df = build_rows(args.n_bases, args.variants, args.families, args.seed, progress=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(summary(df))
    print(f"écrit : {out}")


if __name__ == "__main__":
    main()