from enum import Enum
from pathlib import Path

import lightning as L
from pydantic import BaseModel

from config.data_loader_model import DATA_FOLDER, DataLoaderModel
from data.dcase_task_2.dcase_multi_dataset import DCASEMultiDataset
from data.dcase_task_2.dcase_pydentic import DCASEModel


class DatasetType(str, Enum):
    DCASEModel = "DCASEMultiDataset"


class TrainType(str, Enum):
    all = "all"  # Will be split into train, validation, test
    train = "train"
    validation = "validation"
    fit = "fit"  # Will be split into train, validation
    test = "test"
    prediction = "prediction"
    keep = "keep"


# DATASET = DatasetType.DCASEModel
DATASET = DatasetType.DCASEModel


class DatasetModel(BaseModel):
    dataset_class: DatasetType = DATASET
    dataset_params: DCASEModel = DCASEModel()
    split_type: TrainType = TrainType.all
    max_samples: int | None = None

    def dataset_class_object(self) -> L.LightningDataModule:
        return get_class_from_str(self.dataset_class)


def get_class_from_str(class_name: str):
    return globals()[class_name]


class MergeLabelsModel(BaseModel):
    columns: list[str] | dict[str, list[str]] = ["class"]
    logits: bool = False


class SuperDatasetModel(BaseModel):
    label_names: list[str] = ["machine", "target", "anomaly"]
    merge_labels: dict[str, MergeLabelsModel] = {
        "machine": MergeLabelsModel(columns=["machine"]),
        "target": MergeLabelsModel(columns=["target"]),
        "anomaly": MergeLabelsModel(columns=["y_true"]),
    }
    create_dataset: bool = False


class PreProcessingModel(BaseModel):
    use_preprocessing: bool = False
    save_dir: Path = DATA_FOLDER / Path("PreProcessed")
    file_key: str = "file"
    overwrite: bool = True
    skip: bool = False
    output_format: str = "numpy"  # numpy, tensordict, numpy_memmap
    allow_vram: bool = True


class DatasetModels(BaseModel):
    datasets: list[DatasetModel] = [
        DatasetModel(
            dataset_params=DCASEModel(
                train=True,
            ),
            split_type=TrainType.fit,
        ),
        DatasetModel(
            dataset_params=DCASEModel(
                train=False,
            ),
            split_type=TrainType.test,
        ),
    ]
    data_loader_settings: DataLoaderModel = DataLoaderModel()

    super_dataset: SuperDatasetModel = SuperDatasetModel()

    preprocessor: PreProcessingModel = PreProcessingModel()

    weights_classes: dict[str, list[float]] | None = None  # {"target": []}
