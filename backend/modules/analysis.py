"""Module 2 — Analyse (EDA) : met en forme le profil (aucun calcul propre)."""
from backend.contract import DatasetInfo, Instruction, ModuleName, Report
from backend.profiling import engine


def run(info: DatasetInfo, instruction: Instruction) -> Report:
    profile = engine.get_profile(info)
    # TODO : graphiques, corrélations, échantillons, bandeau d'interprétation,
    #        résumé en langage naturel (API LLM)
    return Report(
        dataset_id=info.dataset_id,
        module=ModuleName.ANALYSIS,
        data_version_after=info.data_version,  # l'EDA ne modifie pas les données
        data={"indicators": profile.indicators},
    )
