"""Boucle de l'orchestrateur : profiler -> décider -> lancer -> valider -> suite.

Chaque (utilisateur, jeu de données) a son état (PipelineState) dans un StateStore.
Interface — deux façons de l'utiliser, au choix :
  - pilotée par l'état (arguments omis) : l'orchestrateur sait où l'on en est
        start(info, chosen) -> execute(info) -> continue_(info)
        answer_suggestion(info, accept=True|False)
    Un appel hors de la bonne phase lève PipelineError.
  - explicite (arguments fournis) : on passe la décision / le rapport soi-même
        execute(info, decision), on_report(info, chosen, report, decision),
        answer_suggestion(info, chosen, suggestion, accept)
    L'état est tout de même mis à jour.
Une Decision vaut : launch / redirect (puis execute), suggest (puis answer_suggestion),
finish (afficher les résultats) ou stop (échec, aucun progrès, plafond : pas de forçage).
"""
import functools
import threading
from datetime import datetime, timezone
from typing import Callable, Optional

from backend.contract import (
    Action, DatasetInfo, Decision, Instruction, ModuleName, Phase, PipelineState, Report,
    ReportStatus, StepRecord,
)
from backend.modules import analysis, cleaning, labeling, mining
from backend.orchestrator import messages, rules
from backend.orchestrator.classifier import DecisionClassifier
from backend.orchestrator.decision import decide
from backend.orchestrator.state import InMemoryStateStore, StateStore
from backend.orchestrator.validation import Validation, Verdict, validate_report
from backend.profiling import engine

# Classifieur entraîné (backend/models/decision_classifier.joblib). None s'il est absent : les règles décident.
CLASSIFIER = DecisionClassifier.load()

# Chaque module expose : run(info, instruction) -> Report
MODULES: dict[ModuleName, Callable[[DatasetInfo, Instruction], Report]] = {
    ModuleName.CLEANING: cleaning.run,
    ModuleName.ANALYSIS: analysis.run,
    ModuleName.LABELING: labeling.run,
    ModuleName.MINING: mining.run,
}

_PHASE_OF = {
    Action.LAUNCH: Phase.READY_TO_RUN,
    Action.REDIRECT: Phase.READY_TO_RUN,
    Action.SUGGEST: Phase.AWAITING_SUGGESTION,
    Action.FINISH: Phase.FINISHED,
    Action.STOP: Phase.STOPPED,
}


class PipelineError(Exception):
    """Appel impossible dans la situation courante (mauvaise phase, mauvaise décision...)."""


def _locked(fn):
    """Un seul appel à la fois par (utilisateur, jeu de données) ; réentrant."""
    @functools.wraps(fn)
    def wrapper(self, info, *args, **kwargs):
        with self._lock_for(info):
            return fn(self, info, *args, **kwargs)
    return wrapper


class Orchestrator:
    def __init__(self, store: Optional[StateStore] = None, max_iterations: int = 3) -> None:
        self.store = store if store is not None else InMemoryStateStore()
        self.max_iterations = max_iterations      # exécutions max d'un même module pour un jeu
        self._locks: dict = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------------ état
    @staticmethod
    def _key(info: DatasetInfo) -> tuple:
        return (info.user_id, info.dataset_id)

    def _lock_for(self, info: DatasetInfo):
        with self._locks_guard:
            return self._locks.setdefault(self._key(info), threading.RLock())

    def get_state(self, info: DatasetInfo) -> Optional[PipelineState]:
        return self.store.get(info.user_id, info.dataset_id)

    @_locked
    def reset(self, info: DatasetInfo) -> None:
        self.store.delete(info.user_id, info.dataset_id)

    def _state(self, info: DatasetInfo, chosen: Optional[ModuleName] = None) -> PipelineState:
        state = self.get_state(info)
        if state is None:
            state = PipelineState(user_id=info.user_id, dataset_id=info.dataset_id,
                                  data_version=info.data_version)
        if chosen is not None:
            state.chosen_module = chosen
        return state

    def _save(self, state: PipelineState) -> None:
        state.updated_at = datetime.now(timezone.utc)
        self.store.save(state)

    def _emit(self, state: PipelineState, decision: Decision) -> Decision:
        """Enregistre une décision dans l'historique et fixe la phase qui en découle."""
        state.pending = decision
        state.decisions.append(decision)
        state.phase = _PHASE_OF[decision.action]
        self._save(state)
        return decision

    # ------------------------------------------------------------------ décision
    def _decide_only(self, info: DatasetInfo, state: PipelineState,
                     ignore_suggestion: bool = False) -> Decision:
        """Profile et décide, sans enregistrer. Une suggestion déjà refusée n'est jamais redemandée."""
        profile = engine.get_profile(info)
        soft = rules.consultative_rule(state.chosen_module, profile)
        declined = soft is not None and soft.required in state.declined_suggestions
        decision = decide(state.chosen_module, profile, ignore_suggestion or declined,
                          classifier=CLASSIFIER)
        if declined and not ignore_suggestion:
            line = f"suggestion « {soft.required.value} » déjà refusée ou appliquée : non redemandée"
            decision = decision.model_copy(update={
                "trace": decision.trace[:-1] + [line] + decision.trace[-1:]})
        state.data_version = info.data_version
        state.problems_before = list(profile.problems)
        return decision

    def _next(self, info: DatasetInfo, state: PipelineState, prefix: str, v: Validation) -> Decision:
        nxt = self._decide_only(info, state)
        nxt = nxt.model_copy(update={
            "message": f"{prefix}\n\n{nxt.message}" if nxt.message else prefix,
            "trace": v.trace + ["→ nouvelle décision sur le profil à jour"] + nxt.trace})
        return self._emit(state, nxt)

    def _stop(self, state: PipelineState, message: str, v: Validation, extra=()) -> Decision:
        return self._emit(state, Decision(
            action=Action.STOP, target_module=state.chosen_module, message=message,
            trace=v.trace + list(extra) + ["décision finale : stop"]))

    @staticmethod
    def _decline(state: PipelineState, module: ModuleName) -> None:
        if module not in state.declined_suggestions:
            state.declined_suggestions.append(module)

    # ------------------------------------------------------------------ interface
    @_locked
    def start(self, info: DatasetInfo, chosen: ModuleName, ignore_suggestion: bool = False) -> Decision:
        """Étape 1 : profiler, appliquer les garde-fous, décider. Repart d'un état neuf."""
        state = PipelineState(user_id=info.user_id, dataset_id=info.dataset_id,
                              chosen_module=chosen, data_version=info.data_version)
        return self._emit(state, self._decide_only(info, state, ignore_suggestion))

    @_locked
    def answer_suggestion(self, info: DatasetInfo, chosen: Optional[ModuleName] = None,
                          suggestion: Optional[Decision] = None,
                          accept: Optional[bool] = None) -> Decision:
        """Réponse à une suggestion consultative (facultative).

        accepter -> décision de lancer le module conseillé (puis execute / on_report ;
                    ensuite retour automatique au module choisi) ;
        ignorer  -> le refus est mémorisé dans l'état : la suggestion n'est plus redemandée.
        """
        if accept is None:
            raise PipelineError("Précisez accept=True (accepter) ou accept=False (ignorer).")
        state = self._state(info, chosen)
        if suggestion is None:
            if state.phase != Phase.AWAITING_SUGGESTION:
                raise PipelineError(f"Aucune suggestion en attente (phase « {state.phase.value} »).")
            suggestion = state.pending
        if (suggestion.action != Action.SUGGEST or suggestion.target_module is None
                or suggestion.instruction is None):
            raise PipelineError("answer_suggestion attend une décision de type « suggest ».")
        chosen = state.chosen_module
        module = suggestion.target_module
        if accept:
            state.consultative_module = module
            return self._emit(state, Decision(
                action=Action.LAUNCH, target_module=module, instruction=suggestion.instruction,
                message=messages.suggestion_accepted(module, chosen),
                trace=suggestion.trace + ["suggestion acceptée par l'utilisateur",
                                          f"décision finale : launch « {module.value} »"]))
        self._decline(state, module)
        nxt = self._decide_only(info, state)
        prefix = messages.suggestion_ignored(module, chosen)
        nxt = nxt.model_copy(update={
            "message": f"{prefix}\n\n{nxt.message}" if nxt.message else prefix,
            "trace": suggestion.trace + ["suggestion ignorée par l'utilisateur"] + nxt.trace})
        return self._emit(state, nxt)

    @_locked
    def execute(self, info: DatasetInfo, decision: Optional[Decision] = None) -> Report:
        """Étape 2 : lancer le module visé par la décision avec sa consigne."""
        state = self._state(info)
        if decision is None:
            if state.phase != Phase.READY_TO_RUN:
                raise PipelineError(f"Rien à exécuter (phase « {state.phase.value} »).")
            decision = state.pending
        if decision.target_module is None or decision.instruction is None:
            raise PipelineError("Cette décision n'a pas de module à lancer.")
        module = decision.target_module
        state.pending = decision
        state.problems_before = list(engine.get_profile(info).problems)   # en cache : gratuit
        state.iterations[module.value] = state.iterations.get(module.value, 0) + 1
        state.phase = Phase.RUNNING
        self._save(state)
        try:
            report = MODULES[module](info, decision.instruction)
        except Exception as exc:  # un module qui plante donne un rapport en échec, pas une exception
            report = Report(dataset_id=info.dataset_id, module=module,
                            status=ReportStatus.FAILED, summary=f"{type(exc).__name__}: {exc}")
        state.last_report = report
        state.phase = Phase.AWAITING_VALIDATION
        self._save(state)
        return report

    @_locked
    def on_report(self, info: DatasetInfo, chosen: Optional[ModuleName] = None,
                  report: Optional[Report] = None, decision: Optional[Decision] = None) -> Decision:
        """Étape 3 : valider le rapport par re-profilage, puis suite, résultats ou arrêt."""
        state = self._state(info, chosen)
        if report is None or decision is None:
            if state.phase != Phase.AWAITING_VALIDATION:
                raise PipelineError(f"Aucun rapport à valider (phase « {state.phase.value} »).")
            report = report if report is not None else state.last_report
            decision = decision if decision is not None else state.pending
        chosen = state.chosen_module
        if chosen is None:
            raise PipelineError("Module choisi inconnu : appelez start d'abord.")
        module = decision.target_module
        consultative = decision.action == Action.SUGGEST or (
            decision.action == Action.LAUNCH and module != chosen)        # conseil accepté
        before, state.problems_before = state.problems_before, None
        version_before = info.data_version

        v = validate_report(info, decision, report, before)
        if v.verdict != Verdict.FAILED:
            info.data_version = v.new_version
        state.data_version = info.data_version
        state.last_report = report
        state.consultative_module = None
        state.steps.append(StepRecord(
            module=module, role=("chosen" if module == chosen else
                                 "suggested" if consultative else "required"),
            data_version_before=version_before, data_version_after=info.data_version,
            problems_before=v.targeted, problems_after=v.remaining,
            progress=v.verdict in (Verdict.RESOLVED, Verdict.PARTIAL), report=report))

        if consultative and v.verdict in (Verdict.FAILED, Verdict.NO_PROGRESS):
            self._decline(state, module)              # facultatif : on avance, sans le redemander
            return self._next(info, state, messages.suggestion_skipped(
                module, chosen, v.reason or "aucune amélioration"), v)
        if v.verdict == Verdict.FAILED:
            return self._stop(state, messages.module_failed(module, v.reason), v)
        if v.verdict == Verdict.NO_PROGRESS:
            return self._stop(state, messages.no_progress(module, v.remaining), v)
        if consultative:                              # conseil appliqué : jamais redemandé
            self._decline(state, module)
            return self._next(info, state, messages.validated(module, v.fixed, [], chosen), v)
        if v.verdict == Verdict.RESOLVED and module == chosen:
            return self._emit(state, Decision(
                action=Action.FINISH, target_module=chosen,
                message=messages.finished(chosen, v.fixed),
                trace=v.trace + ["module choisi terminé et validé : résultats"]))
        if v.verdict == Verdict.PARTIAL and state.iterations.get(module.value, 0) >= self.max_iterations:
            return self._stop(state, messages.max_iterations(module, self.max_iterations, v.remaining),
                              v, ["plafond d'itérations atteint : arrêt"])
        # préalable terminé (RESOLVED) ou correction partielle (PARTIAL) : on redécide sur profil frais
        return self._next(info, state, messages.validated(module, v.fixed, v.remaining, chosen), v)

    def continue_(self, info: DatasetInfo) -> Decision:
        """Pilotée par l'état : valide le dernier rapport et donne la suite."""
        return self.on_report(info)