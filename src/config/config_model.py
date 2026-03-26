import logging
from pathlib import Path

import typer
from pydantic import BaseModel
from pydantic_yaml import parse_yaml_raw_as, to_yaml_str

from config.addons_model import AddonsModel
from config.data_model import DatasetModels
from config.device_model import DeviceModel
from config.feature_model import FeatureModel
from config.fl_model import FederatedLearningModel
from config.logger_model import LoggerModel
from config.network_model import NetworkModel
from config.rl_model import ReinforcementLearningModel
from config.trainer_model import CallbackModel, TrainerModel
from config.tune_model import TuneModel

logger = logging.getLogger("config." + __name__)
logger.setLevel(logging.INFO)


class Config(BaseModel):
    seed: int = 42
    config_path: Path | None = None
    data: DatasetModels = DatasetModels()
    feature: FeatureModel = FeatureModel()
    network: NetworkModel = NetworkModel()
    addons: AddonsModel = AddonsModel()
    logger: LoggerModel = LoggerModel()
    callback: CallbackModel = CallbackModel()
    trainer: TrainerModel = TrainerModel()
    device: DeviceModel = DeviceModel()
    fl: FederatedLearningModel = FederatedLearningModel()
    rl: ReinforcementLearningModel = ReinforcementLearningModel()
    tune: TuneModel = TuneModel()

    def to_yaml(self, **kwargs):
        return to_yaml_str(self, **kwargs)

    @classmethod
    def from_yaml(cls, yaml_str):
        return parse_yaml_raw_as(cls, yaml_str)

    def __repr__(self):
        return self.to_yaml()

    def save(self, path: Path):
        with open(path, "w") as f:
            f.write(self.to_yaml())


def write_example_config(output_path: Path):
    config = Config()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        f.write(config.to_yaml())


def get_nested_attribute(model: BaseModel, keys: list[str]):
    current = model
    for i, key in enumerate(keys):
        if "[" in key:
            list_key, index = key.split("[")
            index = int(index[:-1])
            current = getattr(current, list_key)[index]
        else:
            current = getattr(current, key)
    return current


def set_nested_attribute(model: BaseModel, keys: list[str], value):
    current = get_nested_attribute(model, keys[:-2])
    if "[" in keys[-2]:
        list_key, index = keys[-2].split("[")
        index = int(index[:-1])
        current_list = getattr(current, list_key)
        current_list[index] = value
        setattr(current, list_key, current_list)
    else:
        final_key = keys[-2]
        setattr(current, final_key, value)


def apply_overrides(model: BaseModel, overrides: list[str]):
    for override in overrides:
        key_path, value = override.split("=", 1)
        keys = key_path.split(".")
        try:
            current = get_nested_attribute(model, keys[:-1])

            final_key = keys[-1]
            logger.info(
                f"Override applied: {key_path} = {value} (current value: {getattr(current, final_key)})"
            )
            new_entry = update_pydantic_value(current, final_key, value)

            set_nested_attribute(model, keys, new_entry)

        except (AttributeError, IndexError, ValueError) as e:
            raise typer.BadParameter(f"Invalid override '{override}': {e}")


def update_pydantic_value(current_object: BaseModel, current_key: str, value: str):
    if value[0] == "[":
        value = value.strip("[]").split(",")
    elif value[0] == "{":
        raise ValueError(
            "Dictionary values are not supported in overrides. Please use a different format."
        )

    try:
        current_class = current_object.__class__
        current_dict = current_object.model_dump()
        current_dict[current_key] = value

        return current_class(**current_dict)
    except Exception as e:
        raise ValueError(
            f"Could not update '{current_key}' in {current_object.__class__.__name__}: {e}"
        )


def parse_config(config_path: Path, override: list[str] | None = None) -> Config:
    config = parse_yaml_raw_as(Config, config_path.read_text())
    config.config_path = config_path
    if override:
        apply_overrides(config, override)
    return config
