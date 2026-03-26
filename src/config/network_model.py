from enum import Enum
from pathlib import Path
from typing import Union

import lightning as L
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
)

from config.model_heads import HeadModel
from models.ae.ae_model import AEModel
from models.ae.ae_pydentic import AEConfigModel
from models.ast.ast_module import ASTModel
from models.ast.ast_pydentic import ASTConfigModel


# Used
class ModelType(str, Enum):
    AEModel = "AEModel"
    ASTModel = "ASTModel"


# Change this for the default model configs
MODEL = ModelType.ASTModel


class NetworkModel(BaseModel):
    model_config = ConfigDict(validate_default=True)

    network_class: ModelType = MODEL
    network_params: Union[None, AEConfigModel, ASTConfigModel] = (
        Field(AEConfigModel())
        if MODEL == ModelType.AEModel
        else Field(ASTConfigModel())
        if MODEL == ModelType.ASTModel
        else None
    )
    checkpoint_dir: Union[Path, None] = None

    heads: HeadModel = HeadModel()

    @field_validator("network_params", mode="before")
    @classmethod
    def validate_network_params(cls, v, info: ValidationInfo):
        network_class = info.data.get("network_class")
        if network_class is not None:
            network_class = get_class_from_str(network_class)
        if network_class == AEModel:
            return AEConfigModel(**v) if isinstance(v, dict) else v
        elif network_class == ASTModel:
            return ASTConfigModel(**v) if isinstance(v, dict) else v
        else:
            raise ValueError(f"Unsupported network_class: {network_class}")

    @field_validator("network_class", mode="after")
    @classmethod
    def transform(cls, raw: str) -> L.LightningModule:
        return get_class_from_str(raw)

    @field_serializer("network_class")
    def serialize_network_class(self, value) -> str:
        """Serialize network_class back to string for YAML/JSON output."""
        if isinstance(value, ModelType):
            return value.name
        return value.__name__


def get_class_from_str(class_name: str):
    if isinstance(class_name, ModelType):
        class_name = class_name.value
    elif isinstance(class_name, type):
        return class_name
    return globals()[class_name]
