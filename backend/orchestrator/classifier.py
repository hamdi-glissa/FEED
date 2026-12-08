"""Classifieur de décision (arbre / forêt) : chargement, prédiction, trace en phrases.

Cible : de quoi les données ont-elles besoin avant tout ?  cleaning | labeling | ready
Entrées : perception.extract_features(profile) (indicateurs bruts, NaN accepté).
Fichier : backend/models/decision_classifier.joblib, produit par le notebook d'entraînement,
          dictionnaire {model, feature_names, kind, min_confidence, meta}.
Absent, illisible ou périmé -> load() renvoie None et les règles décident.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from backend.contract import Profile
from backend.orchestrator import perception

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "decision_classifier.joblib"
VALID_LABELS = ("cleaning", "labeling", "ready")

FEATURE_LABELS = {
    "log10_n_rows": "log10 du nombre de lignes",
    "n_columns": "nombre de colonnes",
    "missing_rate_total": "taux global de valeurs manquantes",
    "max_column_missing_rate": "taux de manquants de la pire colonne",
    "exact_dup_rate": "part de lignes en double exactes",
    "approx_dup_rate": "part de lignes en double approchées",
    "encoding_not_utf8": "encodage non UTF-8 (1 = oui)",
    "n_format_columns": "nombre de colonnes au format incohérent",
    "anomaly_rate": "taux d'anomalies",
    "has_labels": "présence d'étiquettes (1 = oui)",
    "class_ratio": "ratio classe minoritaire / majoritaire",
    "n_classes": "nombre de classes",
}


def sklearn_supports_nan() -> bool:
    """Arbres (>= 1.3) et forêts (>= 1.4) acceptent NaN : nécessaire, car un indicateur absent = NaN."""
    import sklearn
    try:
        major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    except ValueError:
        return True
    return (major, minor) >= (1, 4)


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict
    reliable: bool                                   # label valide ET confiance suffisante
    trace: list = field(default_factory=list)        # chemin de décision, en phrases


class DecisionClassifier:
    def __init__(self, model, feature_names, kind: str, min_confidence: float = 0.6,
                 meta: Optional[dict] = None):
        self.model = model
        self.feature_names = list(feature_names)
        self.kind = kind                             # "tree" | "forest"
        self.min_confidence = min_confidence
        self.meta = meta or {}

    # ----- persistance -----------------------------------------------------
    def save(self, path: Optional[Path] = None) -> Path:
        import joblib
        path = Path(path or MODEL_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names,
                     "kind": self.kind, "min_confidence": self.min_confidence,
                     "meta": self.meta}, path)
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> Optional["DecisionClassifier"]:
        """Charge le modèle ; None s'il manque, est illisible ou n'a pas les bonnes features."""
        path = Path(path or MODEL_PATH)
        if not path.exists():
            return None
        if not sklearn_supports_nan():
            log.warning("scikit-learn < 1.4 : modèle ignoré (valeurs NaN non gérées), "
                        "les règles décident. Faire : pip install -U \"scikit-learn>=1.4\"")
            return None
        try:
            import joblib
            bundle = joblib.load(path)
            if list(bundle["feature_names"]) != perception.FEATURE_NAMES:
                log.warning("modèle %s ignoré : features différentes de perception.FEATURE_NAMES", path)
                return None
            return cls(bundle["model"], bundle["feature_names"], bundle["kind"],
                       bundle.get("min_confidence", 0.6), bundle.get("meta"))
        except Exception as exc:  # fichier abîmé, version incompatible...
            log.warning("modèle %s illisible (%s) : les règles décident", path, exc)
            return None

    # ----- prédiction ------------------------------------------------------
    def predict(self, profile: Profile) -> Optional[Prediction]:
        """None si le profil n'est pas un CSV (le classifieur n'est entraîné que sur des CSV)."""
        feats = perception.extract_features(profile)
        if feats is None:
            return None
        x = np.array([[feats.get(n, float("nan")) for n in self.feature_names]], dtype=float)
        proba = self.model.predict_proba(x)[0]
        classes = [str(c) for c in self.model.classes_]
        best = int(np.argmax(proba))
        label, conf = classes[best], float(proba[best])
        trace = (self._tree_trace(x) if self.kind == "tree"
                 else self._forest_trace(x, proba, classes))
        return Prediction(
            label=label, confidence=conf,
            probabilities={c: round(float(p), 3) for c, p in zip(classes, proba)},
            reliable=label in VALID_LABELS and conf >= self.min_confidence, trace=trace)

    # ----- trace : chemin de décision traduit en phrases -------------------
    def _tree_trace(self, x: np.ndarray) -> list:
        tree = self.model.tree_
        nodes = list(self.model.decision_path(x).indices)        # racine -> feuille
        lines = []
        for node, nxt in zip(nodes[:-1], nodes[1:]):
            name = self.feature_names[tree.feature[node]]
            label = FEATURE_LABELS.get(name, name)
            value = x[0, tree.feature[node]]
            if math.isnan(value):
                lines.append(f"{label} : indicateur indisponible")
                continue
            op = "≤" if nxt == tree.children_left[node] else ">"
            lines.append(f"{label} = {value:.3g} {op} {tree.threshold[node]:.3g}")
        return lines

    def _forest_trace(self, x: np.ndarray, proba: np.ndarray, classes: list) -> list:
        n = len(self.model.estimators_)
        lines = [f"vote de {n} arbres : " + ", ".join(f"{c} {p:.0%}" for c, p in zip(classes, proba))]
        for i in np.argsort(self.model.feature_importances_)[::-1][:3]:
            name, v = self.feature_names[i], x[0, i]
            shown = "indisponible" if math.isnan(v) else f"{v:.3g}"
            lines.append(f"indicateur important : {FEATURE_LABELS.get(name, name)} = {shown}")
        return lines