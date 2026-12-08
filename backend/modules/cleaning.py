"""Module 1 — Nettoyage : CORRIGE uniquement ce que la consigne demande.

La détection est faite par le moteur de profilage ; ce module n'exécute que
les corrections listées dans instruction.problems_to_fix, dans un ordre fixe.
"""
from backend.contract import (
    DatasetInfo, DatasetType, Instruction, ModuleName, ProblemType, Report,
)

# Ordre fixe des corrections CSV
CSV_ORDER = [
    ProblemType.ENCODING,
    ProblemType.FORMAT,
    ProblemType.MISSING_VALUES,
    ProblemType.DUPLICATES,
    ProblemType.CONSTRAINT_VIOLATION,
    ProblemType.ANOMALIES,
]

# TODO : une fonction de correction par ProblemType (CSV puis images)
FIXERS: dict = {}


def run(info: DatasetInfo, instruction: Instruction) -> Report:
    wanted = {p.type for p in instruction.problems_to_fix}
    actions_done: list[str] = []
    if info.type == DatasetType.CSV:
        for problem_type in CSV_ORDER:
            if problem_type in wanted and problem_type in FIXERS:
                actions_done.append(FIXERS[problem_type](info))
    # TODO : branche images (CORRUPTED_FILES, LOW_RESOLUTION, NOISE, BLUR, ...)
    return Report(
        dataset_id=info.dataset_id,
        module=ModuleName.CLEANING,
        data_version_after=info.data_version + (1 if actions_done else 0),
        actions_done=actions_done,
    )
