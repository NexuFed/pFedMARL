from pathlib import Path

from pydantic import BaseModel, model_validator

from config.data_loader_model import LOG_FOLDER


class LoggerModel(BaseModel):
    experiment_name: str = "pFedMARL"
    run_name: str = "default"

    tensorboard_use: bool = True
    tensorboard_dir: Path = LOG_FOLDER / Path("tensorboard")

    mlflow_use: bool = False
    mlflow_uri: str = "file://" + str(LOG_FOLDER / Path("mlflow"))
    mlflow_log_model: bool = False
    log_system_metrics: bool = False

    dagshub_use: bool = False
    dagshub_owner: str = ""
    dagshub_repo: str = ""
    dagshub_token: str = ""

    log_dir: Path = LOG_FOLDER / Path("logging")
    model_dir: Path = LOG_FOLDER / Path("models")

    study_name: str | None = "pFedMARL-study"
    optuna_store: str | Path = LOG_FOLDER / Path("optuna/optuna.log")

    dvc_use: bool = False
    dvc_dir: Path = LOG_FOLDER / Path("dvc")

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_fields(cls, data):
        if isinstance(data, dict) and "logger_name" in data:
            data = data.copy()
            data["experiment_name"] = data.pop("logger_name")
        return data
