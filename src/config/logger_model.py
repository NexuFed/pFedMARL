from pathlib import Path

from pydantic import BaseModel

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

    log_dir: Path = LOG_FOLDER / Path("logging")
    model_dir: Path = LOG_FOLDER / Path("models")
