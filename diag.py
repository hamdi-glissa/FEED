"""Diagnostic : trouve les jeux où un défaut 'format' est injecté mais non vu par le profilage.
Lancer depuis la racine du projet :  python diag_format.py   (ou python -W ignore diag_format.py)
"""
import json
from pathlib import Path

import numpy as np

from backend.contract import DatasetInfo, DatasetType
from backend.profiling.csv_profile import profile_csv
from backend.training import synthetic as syn

OUT = Path("data/working/diag")
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(3)                       # mêmes paramètres que le test
found = 0
for g in range(10):
    family = ["classif", "blobs"][g % 2]
    clean = syn.make_clean_base(family, rng)
    for v in range(3):
        df, inj = syn.degrade(clean, family, g, rng)
        if inj.n_format_cols == 0:
            continue
        path = OUT / f"g{g}_v{v}.csv"
        df.to_csv(path, index=False, encoding="latin-1" if inj.latin1 else "utf-8")
        prof = profile_csv(DatasetInfo(dataset_id="d", user_id="u", name=path.name,
                                       type=DatasetType.CSV, path=str(path)))
        if any(p.type.value == "format" for p in prof.problems):
            continue
        found += 1
        print(f"\n=== NON DÉTECTÉ : {path}  mode={inj.mode} lignes={len(df)} "
              f"n_format_cols={inj.n_format_cols} latin1={inj.latin1} unlabeled={inj.unlabeled}")
        print("problèmes vus :", [p.type.value for p in prof.problems])
        print("encodage détecté :", prof.indicators.get("encoding"))
        print("parsing_notes :", json.dumps(prof.indicators.get("parsing_notes"), default=str)[:600])
        print(df.head(4).to_string())
print(f"\n{found} cas non détecté(s). Fichiers dans {OUT}")