"""Module 3 — Étiquetage & Augmentation, selon instruction.labeling_task."""
from backend.contract import DatasetInfo, Instruction, LabelingTask, ModuleName, Report


def run(info: DatasetInfo, instruction: Instruction) -> Report:
    task = instruction.labeling_task
    actions_done: list[str] = []
    if task in (LabelingTask.LABEL, LabelingTask.BOTH):
        pass  # TODO : CLIP zero-shot (images) / clustering + nommage (CSV)
              #        utiliser instruction.class_names s'ils sont fournis
    if task in (LabelingTask.BALANCE, LabelingTask.BOTH):
        pass  # TODO : transformations (images) / SMOTE-ADASYN (CSV)
    return Report(
        dataset_id=info.dataset_id,
        module=ModuleName.LABELING,
        data_version_after=info.data_version + (1 if actions_done else 0),
        actions_done=actions_done,
    )
