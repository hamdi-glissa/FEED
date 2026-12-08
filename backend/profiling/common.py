"""Seuils et utilitaires partagés par le moteur de profilage."""
from collections import Counter

SMALL_DATASET_ROWS = 500      # CSV : en dessous, jeu de données réduit
SMALL_DATASET_IMAGES = 200    # images : idem
IMBALANCE_RATIO = 0.3         # classe minoritaire / majoritaire sous ce seuil => déséquilibre
NUMERIC_THRESHOLD = 0.8       # part de valeurs convertibles pour qualifier une colonne de numérique / date
MIN_IMAGE_SIDE = 64           # pixels : en dessous, basse résolution
PHASH_MAX_DISTANCE = 5        # distance de Hamming max pour deux quasi-doublons
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
MAX_LISTED = 20               # nb max d'éléments listés dans Problem.where
MAX_ROWS_FULL = 100_000       # CSV : au-delà, profil sur échantillon
SAMPLE_ROWS = 50_000          # taille de l'échantillon CSV
MAX_IMAGES_FULL = 3_000       # images : au-delà, profil sur échantillon
SAMPLE_IMAGES = 2_000         # taille de l'échantillon d'images
SAMPLE_SEED = 42              # échantillon reproductible
def sample_note(n_sample: int, n_total: int) -> str:
    return f"(échantillon de {n_sample} sur {n_total})"

def class_balance(labels) -> dict:
    """Effectifs par classe, ratio minoritaire/majoritaire, déséquilibre ou non."""
    counts = Counter(str(label) for label in labels)
    ratio = None
    if len(counts) >= 2:
        ratio = round(min(counts.values()) / max(counts.values()), 3)
    return {
        "counts": dict(counts),
        "ratio": ratio,
        "is_imbalanced": ratio is not None and ratio < IMBALANCE_RATIO,
    }