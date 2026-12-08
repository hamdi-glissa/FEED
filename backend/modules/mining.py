"""Module 4 — Fouille de données."""
from backend.contract import DatasetInfo, Instruction, ModuleName, Report


def run(info: DatasetInfo, instruction: Instruction) -> Report:
    # TODO : corrélations, règles d'association, clustering, anomalies
    #        (auto-encodeur du moteur de profilage), embeddings CLIP (images),
    #        traduction en langage naturel (API LLM)
    return Report(
        dataset_id=info.dataset_id,
        module=ModuleName.MINING,
        data_version_after=info.data_version,  # la fouille ne modifie pas les données
    )
