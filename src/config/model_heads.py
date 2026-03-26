from pydantic import BaseModel


class ClassifierModel(BaseModel):
    label_name: str = "class"
    label_index: int | None = None
    num_classes: int | None = None
    multi_label: bool = False
    loss_weight: float = 1.0


class HeadModel(BaseModel):
    classifiers: list[ClassifierModel] = [
        ClassifierModel(label_name="machine"),
        # ClassifierModel(
        #     label_name="class_logits", label_index=1, num_classes=8, multi_label=True
        # ),
    ]
