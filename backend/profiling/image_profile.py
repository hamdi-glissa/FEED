"""Profil d'un dossier d'images (lecture seule) : détections classiques.

Convention : si les images sont rangées en sous-dossiers (dossier/chat/a.jpg),
le nom du sous-dossier est la classe. Images à la racine = non étiquetées.
"""
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError

from backend.contract import DatasetInfo, Problem, ProblemType, Profile
from backend.profiling.common import (
    IMAGE_EXTENSIONS, MAX_LISTED, MIN_IMAGE_SIDE, PHASH_MAX_DISTANCE,
    SMALL_DATASET_IMAGES, class_balance,
)


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _inspect(path: Path):
    """Retourne (corrompue ?, (largeur, hauteur), hash perceptuel sous forme d'entier)."""
    try:
        with Image.open(path) as img:
            img.verify()                      # vérifie la structure du fichier
        with Image.open(path) as img:         # verify() invalide l'objet : on rouvre
            img.load()                        # force le décodage complet (fichier tronqué)
            return False, img.size, int(str(imagehash.phash(img)), 16)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return True, None, None


def _near_duplicate_groups(hashes: dict[str, int]) -> list[list[str]]:
    """Regroupe les images dont les hash perceptuels sont proches (distance de Hamming)."""
    names = list(hashes)
    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if (hashes[names[i]] ^ hashes[names[j]]).bit_count() <= PHASH_MAX_DISTANCE:
                parent[find(j)] = find(i)
    groups: dict[int, list[str]] = defaultdict(list)
    for i, name in enumerate(names):
        groups[find(i)].append(name)
    return [g for g in groups.values() if len(g) > 1]


def profile_images(info: DatasetInfo) -> Profile:
    root = Path(info.path)
    images = list_images(root)
    corrupted, low_res, sizes, hashes = [], [], {}, {}

    for path in images:
        rel = str(path.relative_to(root))
        is_bad, size, phash = _inspect(path)
        if is_bad:
            corrupted.append(rel)
            continue
        sizes[rel] = size
        hashes[rel] = phash
        if min(size) < MIN_IMAGE_SIDE:
            low_res.append(rel)

    groups = _near_duplicate_groups(hashes)
    n_redundant = sum(len(g) - 1 for g in groups)
    labels = [Path(rel).parts[0] for rel in hashes if len(Path(rel).parts) > 1]
    balance = class_balance(labels) if labels else None
    problems: list[Problem] = []

    if corrupted:
        problems.append(Problem(type=ProblemType.CORRUPTED_FILES, count=len(corrupted),
                                where=corrupted[:MAX_LISTED]))
    if low_res:
        problems.append(Problem(type=ProblemType.LOW_RESOLUTION, count=len(low_res),
                                where=low_res[:MAX_LISTED],
                                detail=f"côté le plus court < {MIN_IMAGE_SIDE} px"))
    if groups:
        problems.append(Problem(type=ProblemType.NEAR_DUPLICATES, count=n_redundant,
                                where=[g[0] for g in groups][:MAX_LISTED],
                                detail=f"{len(groups)} groupes de quasi-doublons"))
    if not labels:
        problems.append(Problem(type=ProblemType.UNLABELED,
                                detail="aucun sous-dossier de classe trouvé"))
    elif balance["is_imbalanced"]:
        problems.append(Problem(type=ProblemType.CLASS_IMBALANCE,
                                count=min(balance["counts"].values()),
                                detail=f"ratio minoritaire / majoritaire = {balance['ratio']}"))
    if len(images) < SMALL_DATASET_IMAGES:
        problems.append(Problem(type=ProblemType.SMALL_DATASET, count=len(images)))

    # TODO (étapes modèle) : NOISE et BLUR via les CNN

    indicators = {
        "n_images": len(images),
        "n_corrupted": len(corrupted),
        "n_low_resolution": len(low_res),
        "min_side": min((min(s) for s in sizes.values()), default=None),
        "n_near_duplicate_groups": len(groups),
        "n_redundant_images": n_redundant,
        "has_labels": bool(labels),
        "class_balance": balance,
        "is_small": len(images) < SMALL_DATASET_IMAGES,
    }
    return Profile(dataset_id=info.dataset_id, data_version=info.data_version,
                   indicators=indicators, problems=problems)