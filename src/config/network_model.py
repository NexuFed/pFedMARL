from enum import Enum
from pathlib import Path

import lightning as L
from pydantic import BaseModel, Field, ValidationInfo, field_serializer, field_validator

from config.model_heads import HeadModel
from models.ae.ae_model import AEModel
from models.ae.ae_pydentic import AEConfigModel
from models.ast.ast_module import ASTModel
from models.ast.ast_pydentic import ASTConfigModel


class ModelType(str, Enum):
    AEModel = "AEModel"
    ASTModel = "ASTModel"


# Change this for the default model configs
MODEL = ModelType.ASTModel


class NetworkModel(BaseModel):
    network_class: ModelType | type[L.LightningModule] = Field(
        default=MODEL,
        validate_default=True,
    )
    network_params: AEConfigModel | ASTConfigModel = (
        AEConfigModel() if MODEL == ModelType.AEModel else ASTConfigModel()
    )
    checkpoint_dir: Path | None = None

    heads: HeadModel = HeadModel()

    @field_validator("network_params", mode="before")
    @classmethod
    def validate_network_params(cls, v, info: ValidationInfo):
        network_class = info.data.get("network_class")
        if network_class in {AEModel, ModelType.AEModel, "AEModel"}:
            return AEConfigModel(**v)
        elif network_class in {ASTModel, ModelType.ASTModel, "ASTModel"}:
            return ASTConfigModel(**v)
        else:
            raise ValueError(f"Unsupported network_class: {network_class}")

    @field_validator("network_class", mode="after")
    @classmethod
    def transform(cls, raw: str) -> L.LightningModule:
        return get_class_from_str(raw)

    @field_serializer("network_class")
    def serialize_network_class(self, value) -> str:
        """Serialize network_class back to string for YAML/JSON output."""
        if hasattr(value, "__name__"):
            return value.__name__
        if isinstance(value, ModelType):
            return value.value
        return str(value)


def get_class_from_str(class_name: str):
    return globals()[class_name]
