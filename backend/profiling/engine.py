"""Moteur de profilage : point d'entrée unique + cache (mémoire puis disque).

Un profil en cache n'est réutilisé que si TOUT correspond :
  - data_version : incrémentée par les modules quand ils modifient les données
  - empreinte    : taille / date du fichier (ou du dossier), détecte une modification
                   faite hors du pipeline (fichier remplacé à la main, par exemple)
  - paramètres   : label_column, bounds... (d'autres paramètres = un autre profil)
  - schéma       : PROFILE_SCHEMA_VERSION, à incrémenter quand on change les détections
Les modules n'ont pas à gérer le cache : incrémenter data_version ou appeler
invalidate() suffit.
"""
import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

from backend.contract import DatasetInfo, DatasetType, Profile
from backend.profiling.csv_profile import profile_csv
from backend.profiling.image_profile import profile_images

PROFILE_SCHEMA_VERSION = 1
CACHE_DIR = Path("data/working/profiles")
MAX_MEMORY_ENTRIES = 128

stats = {"memory_hit": 0, "disk_hit": 0, "miss": 0}  # utile pour les tests et le suivi

_MEMORY: "OrderedDict[str, dict]" = OrderedDict()  # dataset_id -> {"key", "profile"}
_LOCKS: dict[str, threading.Lock] = {}
_GUARD = threading.Lock()  # protège _MEMORY, _LOCKS et stats


# --------------------------------------------------------------------------
# Clé de cache
# --------------------------------------------------------------------------
def _fingerprint(info: DatasetInfo) -> str:
    """Empreinte bon marché des données : détecte une modification hors pipeline."""
    path = Path(info.path)
    if info.type == DatasetType.CSV:
        st = path.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    n = size = newest = 0
    for dirpath, _, files in os.walk(path):
        for name in files:
            st = os.stat(os.path.join(dirpath, name))
            n += 1
            size += st.st_size
            newest = max(newest, st.st_mtime_ns)
    return f"{n}:{size}:{newest}"


def _make_key(info: DatasetInfo, params: dict) -> dict:
    digest = hashlib.md5(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()
    return {
        "schema": PROFILE_SCHEMA_VERSION,
        "data_version": info.data_version,
        "fingerprint": _fingerprint(info),
        "params": digest[:10],
    }


# --------------------------------------------------------------------------
# Stockage : mémoire (LRU) et disque (un JSON par dataset)
# --------------------------------------------------------------------------
def _lock_for(dataset_id: str) -> threading.Lock:
    with _GUARD:
        return _LOCKS.setdefault(dataset_id, threading.Lock())


def _count(name: str) -> None:
    with _GUARD:
        stats[name] += 1


def _cache_file(dataset_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset_id):
        raise ValueError(f"dataset_id invalide : {dataset_id!r}")
    return CACHE_DIR / f"{dataset_id}.json"


def _mem_get(dataset_id: str):
    with _GUARD:
        entry = _MEMORY.get(dataset_id)
        if entry is not None:
            _MEMORY.move_to_end(dataset_id)
        return entry


def _mem_put(dataset_id: str, entry: dict) -> None:
    with _GUARD:
        _MEMORY[dataset_id] = entry
        _MEMORY.move_to_end(dataset_id)
        while len(_MEMORY) > MAX_MEMORY_ENTRIES:
            _MEMORY.popitem(last=False)


def _disk_get(dataset_id: str):
    try:
        data = json.loads(_cache_file(dataset_id).read_text(encoding="utf-8"))
        return {"key": data["key"], "profile": Profile.model_validate(data["profile"])}
    except (OSError, ValueError, KeyError, TypeError):
        return None  # absent ou corrompu : on recalcule


def _disk_put(dataset_id: str, entry: dict) -> None:
    try:
        path = _cache_file(dataset_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        payload = {"key": entry["key"], "profile": json.loads(entry["profile"].model_dump_json())}
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)  # écriture atomique : jamais de fichier à moitié écrit
    except OSError:
        pass  # le cache ne doit jamais faire échouer le profilage


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
def get_profile(info: DatasetInfo, **params) -> Profile:
    """Profil du dataset, depuis le cache s'il est encore valide.

    params : transmis à profile_csv (label_column, bounds), CSV uniquement.
    """
    _cache_file(info.dataset_id)  # valide l'identifiant
    key = _make_key(info, params)
    with _lock_for(info.dataset_id):  # deux appels simultanés ne calculent qu'une fois
        entry = _mem_get(info.dataset_id)
        if entry is not None and entry["key"] == key:
            _count("memory_hit")
            return entry["profile"]
        entry = _disk_get(info.dataset_id)
        if entry is not None and entry["key"] == key:
            _count("disk_hit")
            _mem_put(info.dataset_id, entry)
            return entry["profile"]
        _count("miss")
        compute = profile_csv if info.type == DatasetType.CSV else profile_images
        entry = {"key": key, "profile": compute(info, **params)}
        _mem_put(info.dataset_id, entry)
        _disk_put(info.dataset_id, entry)
        return entry["profile"]


def invalidate(dataset_id: str) -> None:
    """À appeler quand les données changent ou sont supprimées."""
    path = _cache_file(dataset_id)
    with _lock_for(dataset_id):
        with _GUARD:
            _MEMORY.pop(dataset_id, None)
        try:
            path.unlink()
        except FileNotFoundError:
            pass