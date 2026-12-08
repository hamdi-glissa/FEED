"""Contrat de données partagé entre tous les composants.

Règle : aucun composant ne s'échange autre chose que ces objets.
  Profil      -> produit par le moteur de profilage, lu par l'orchestrateur et l'EDA
  Consigne    -> produite par l'orchestrateur, lue par le module cible
  Décision    -> produite par l'orchestrateur, lue par l'interface
  Rapport     -> produit par un module, validé par l'orchestrateur
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------
# Énumérations
# --------------------------------------------------------------------------
class DatasetType(str, Enum):
    CSV = "csv"
    IMAGES = "images"


class ModuleName(str, Enum):
    CLEANING = "cleaning"
    ANALYSIS = "analysis"
    LABELING = "labeling"  # étiquetage & augmentation
    MINING = "mining"


class ProblemType(str, Enum):
    # --- à corriger par le Nettoyage ---
    ENCODING = "encoding"
    FORMAT = "format"                      # types, unités, dates, orthographe (CSV) / mode couleur (images)
    MISSING_VALUES = "missing_values"
    DUPLICATES = "duplicates"
    CONSTRAINT_VIOLATION = "constraint_violation"
    ANOMALIES = "anomalies"
    CORRUPTED_FILES = "corrupted_files"
    LOW_RESOLUTION = "low_resolution"
    NOISE = "noise"
    BLUR = "blur"
    NEAR_DUPLICATES = "near_duplicates"
    # --- à traiter par Étiquetage & Augmentation ---
    CLASS_IMBALANCE = "class_imbalance"
    UNLABELED = "unlabeled"
    SMALL_DATASET = "small_dataset"


# Quel module sait corriger quel problème.
PROBLEM_TO_MODULE: dict[ProblemType, ModuleName] = {
    ProblemType.ENCODING: ModuleName.CLEANING,
    ProblemType.FORMAT: ModuleName.CLEANING,
    ProblemType.MISSING_VALUES: ModuleName.CLEANING,
    ProblemType.DUPLICATES: ModuleName.CLEANING,
    ProblemType.CONSTRAINT_VIOLATION: ModuleName.CLEANING,
    ProblemType.ANOMALIES: ModuleName.CLEANING,
    ProblemType.CORRUPTED_FILES: ModuleName.CLEANING,
    ProblemType.LOW_RESOLUTION: ModuleName.CLEANING,
    ProblemType.NOISE: ModuleName.CLEANING,
    ProblemType.BLUR: ModuleName.CLEANING,
    ProblemType.NEAR_DUPLICATES: ModuleName.CLEANING,
    ProblemType.CLASS_IMBALANCE: ModuleName.LABELING,
    ProblemType.UNLABELED: ModuleName.LABELING,
    ProblemType.SMALL_DATASET: ModuleName.LABELING,
}


class LabelingTask(str, Enum):
    BALANCE = "balance"
    LABEL = "label"
    BOTH = "both"


class Action(str, Enum):
    LAUNCH = "launch"      # le module choisi est adapté : on le lance
    REDIRECT = "redirect"  # un autre module doit passer avant (obligatoire)
    SUGGEST = "suggest"    # suggestion consultative : l'utilisateur peut ignorer
    FINISH = "finish"      # plus rien à faire : afficher les résultats
    STOP = "stop"          # impossible d'avancer (échec, aucun progrès) : pas de forçage


class ReportStatus(str, Enum):
    DONE = "done"
    FAILED = "failed"


# --------------------------------------------------------------------------
# Dataset (référence légère, la persistance est gérée ailleurs)
# --------------------------------------------------------------------------
class DatasetInfo(BaseModel):
    dataset_id: str
    user_id: str
    name: str
    type: DatasetType
    path: str                    # fichier CSV ou dossier d'images
    data_version: int = 1        # +1 à chaque modification (invalide le profil)
    uploaded_at: datetime = Field(default_factory=_now)


# --------------------------------------------------------------------------
# Profil (moteur de profilage -> orchestrateur / EDA)
# --------------------------------------------------------------------------
class Problem(BaseModel):
    type: ProblemType
    count: int = 0                                   # nb d'éléments concernés
    where: list[str] = Field(default_factory=list)   # colonnes / fichiers concernés
    detail: str = ""                                 # ex. "312 valeurs N/A"


class Profile(BaseModel):
    dataset_id: str
    data_version: int
    computed_at: datetime = Field(default_factory=_now)
    is_sampled: bool = False
    indicators: dict[str, Any] = Field(default_factory=dict)  # chiffres bruts
    problems: list[Problem] = Field(default_factory=list)     # détections typées


# --------------------------------------------------------------------------
# Consigne et décision (orchestrateur)
# --------------------------------------------------------------------------
class Instruction(BaseModel):
    """Ce que l'orchestrateur demande exactement à un module."""
    target_module: ModuleName
    problems_to_fix: list[Problem] = Field(default_factory=list)  # Nettoyage
    labeling_task: Optional[LabelingTask] = None                  # Module 3
    class_names: Optional[list[str]] = None                       # optionnel (utilisateur)
    params: dict[str, Any] = Field(default_factory=dict)


class Decision(BaseModel):
    action: Action
    target_module: Optional[ModuleName] = None
    instruction: Optional[Instruction] = None
    message: str = ""                                    # texte affiché à l'utilisateur
    trace: list[str] = Field(default_factory=list)       # chemin de décision


# --------------------------------------------------------------------------
# Rapport (module -> orchestrateur)
# --------------------------------------------------------------------------
class Report(BaseModel):
    dataset_id: str
    module: ModuleName
    status: ReportStatus = ReportStatus.DONE
    created_at: datetime = Field(default_factory=_now)
    data_version_after: int = 0
    actions_done: list[str] = Field(default_factory=list)  # ce qui a été fait
    data: dict[str, Any] = Field(default_factory=dict)     # data_json (vue avancée)
    summary: str = ""                                      # résumé en langage naturel


# --------------------------------------------------------------------------
# État du pipeline (orchestrateur) — un état par (utilisateur, jeu de données)
# --------------------------------------------------------------------------
class Phase(str, Enum):
    IDLE = "idle"                                # rien démarré
    AWAITING_SUGGESTION = "awaiting_suggestion"  # l'utilisateur doit accepter ou ignorer
    READY_TO_RUN = "ready_to_run"                # une décision de lancement attend l'exécution
    RUNNING = "running"                          # un module est en cours
    AWAITING_VALIDATION = "awaiting_validation"  # rapport reçu, re-profilage à faire
    FINISHED = "finished"
    STOPPED = "stopped"                          # échec ou absence de progrès


class StepRecord(BaseModel):
    """Une exécution de module et ce que le re-profilage a constaté."""
    at: datetime = Field(default_factory=_now)
    module: ModuleName
    role: str                                    # "required" | "suggested" | "chosen"
    data_version_before: int
    data_version_after: int
    problems_before: list[Problem] = Field(default_factory=list)   # problèmes visés avant
    problems_after: list[Problem] = Field(default_factory=list)    # problèmes visés qui restent
    progress: Optional[bool] = None
    report: Optional[Report] = None


class PipelineState(BaseModel):
    user_id: str
    dataset_id: str
    chosen_module: Optional[ModuleName] = None
    phase: Phase = Phase.IDLE
    data_version: int = 1
    declined_suggestions: list[ModuleName] = Field(default_factory=list)  # refusées ou déjà passées
    consultative_module: Optional[ModuleName] = None
    pending: Optional[Decision] = None                    # dernière décision, en attente d'action
    last_report: Optional[Report] = None
    problems_before: Optional[list[Problem]] = None       # profil juste avant le module en cours
    iterations: dict[str, int] = Field(default_factory=dict)   # exécutions par module (plafond anti-boucle)
    decisions: list[Decision] = Field(default_factory=list)    # historique des décisions
    steps: list[StepRecord] = Field(default_factory=list)      # historique des exécutions
    updated_at: datetime = Field(default_factory=_now)