"""Point d'entrée de l'API.  Lancer depuis la racine du projet :

    uvicorn backend.main:app --reload
"""
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from backend.contract import DatasetInfo, DatasetType, Decision, ModuleName, PipelineState
from backend.orchestrator.orchestrator import Orchestrator, PipelineError
from backend.orchestrator.state import JsonStateStore

UPLOADS = Path("data/uploads")
UPLOADS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Plateforme de préparation de données")
orchestrator = Orchestrator(JsonStateStore())   # état du pipeline par (utilisateur, jeu de données)

# TODO (Epic 1) : remplacer par une vraie base de données liée à l'utilisateur.
DATASETS: dict[str, DatasetInfo] = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/datasets")
def upload_dataset(file: UploadFile = File(...), user_id: str = "demo") -> DatasetInfo:
    """Dépose un fichier CSV (les dossiers d'images viendront plus tard)."""
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Pour l'instant seuls les fichiers .csv sont acceptés.")
    dataset_id = uuid.uuid4().hex[:8]
    path = UPLOADS / f"{dataset_id}_{file.filename}"
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    info = DatasetInfo(
        dataset_id=dataset_id,
        user_id=user_id,
        name=file.filename,
        type=DatasetType.CSV,
        path=str(path),
    )
    DATASETS[dataset_id] = info
    return info


def _info(dataset_id: str) -> DatasetInfo:
    info = DATASETS.get(dataset_id)
    if info is None:
        raise HTTPException(404, "Jeu de données introuvable.")
    return info


@app.post("/datasets/{dataset_id}/run")
def run_module(dataset_id: str, module: ModuleName) -> Decision:
    """L'utilisateur choisit un module ; l'orchestrateur décide de la suite (état réinitialisé)."""
    return orchestrator.start(_info(dataset_id), module)


@app.post("/datasets/{dataset_id}/suggestion")
def answer_suggestion(dataset_id: str, accept: bool) -> Decision:
    """Accepter (true) ou ignorer (false) la suggestion consultative en attente."""
    try:
        return orchestrator.answer_suggestion(_info(dataset_id), accept=accept)
    except PipelineError as exc:
        raise HTTPException(409, str(exc))


@app.post("/datasets/{dataset_id}/step")
def step(dataset_id: str) -> Decision:
    """Exécute la décision en attente, valide par re-profilage et renvoie la décision suivante."""
    info = _info(dataset_id)
    try:
        orchestrator.execute(info)
        return orchestrator.continue_(info)
    except PipelineError as exc:
        raise HTTPException(409, str(exc))


@app.get("/datasets/{dataset_id}/state")
def get_state(dataset_id: str) -> PipelineState:
    state = orchestrator.get_state(_info(dataset_id))
    if state is None:
        raise HTTPException(404, "Aucun pipeline démarré pour ce jeu de données.")
    return state


@app.delete("/datasets/{dataset_id}/state")
def reset_state(dataset_id: str) -> dict:
    orchestrator.reset(_info(dataset_id))
    return {"status": "reset"}