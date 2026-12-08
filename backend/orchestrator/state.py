"""Stockage de l'état du pipeline, derrière une interface (mémoire ou JSON).

Passer plus tard à une base de données = écrire une 3e classe avec les mêmes 3 méthodes.
La clé est TOUJOURS (user_id, dataset_id) : deux utilisateurs ne partagent jamais un état.
Report.data doit rester sérialisable en JSON (c'est le « data_json » du projet).
"""
import json
import re
from pathlib import Path
from typing import Optional, Protocol

from backend.contract import PipelineState


class StateStore(Protocol):
    def get(self, user_id: str, dataset_id: str) -> Optional[PipelineState]: ...
    def save(self, state: PipelineState) -> None: ...
    def delete(self, user_id: str, dataset_id: str) -> None: ...


class InMemoryStateStore:
    def __init__(self) -> None:
        self._data: dict = {}

    def get(self, user_id: str, dataset_id: str) -> Optional[PipelineState]:
        raw = self._data.get((user_id, dataset_id))
        # copie via JSON : modifier l'objet reçu ne modifie pas le stockage tant qu'on n'appelle pas save
        return PipelineState.model_validate_json(raw) if raw else None

    def save(self, state: PipelineState) -> None:
        self._data[(state.user_id, state.dataset_id)] = state.model_dump_json()

    def delete(self, user_id: str, dataset_id: str) -> None:
        self._data.pop((user_id, dataset_id), None)


class JsonStateStore:
    """Un fichier JSON par (utilisateur, jeu de données), écrit de façon atomique."""

    def __init__(self, directory="data/working/pipeline") -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, user_id: str, dataset_id: str) -> Path:
        def safe(text: str) -> str:
            return re.sub(r"[^A-Za-z0-9_-]", "_", text)
        return self.dir / f"{safe(user_id)}__{safe(dataset_id)}.json"

    def get(self, user_id: str, dataset_id: str) -> Optional[PipelineState]:
        path = self._path(user_id, dataset_id)
        if not path.exists():
            return None
        return PipelineState.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def save(self, state: PipelineState) -> None:
        path = self._path(state.user_id, state.dataset_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def delete(self, user_id: str, dataset_id: str) -> None:
        path = self._path(user_id, dataset_id)
        if path.exists():
            path.unlink()