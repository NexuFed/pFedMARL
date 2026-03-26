import logging
from enum import Enum
from pathlib import Path

import lightning as L
import numpy as np
import torch
import torchaudio
import torchmetrics
import torchvision

logger = logging.getLogger("config." + __name__)

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "level": "INFO",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": "ERROR",
    },
    "loggers": {
        "lightning.pytorch": {
            "level": "WARNING",
            "handlers": ["console"],
            "propagate": False,
        },
        "tqdm": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "environment": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "config": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "model": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "main": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
    },
}


def print_stats():
    logger.info(f"PyTorch Version: {torch.__version__}")
    logger.info(f"Lightning Version: {L.__version__}")
    logger.info(f"Torchvision Version: {torchvision.__version__}")
    logger.info(f"Torchaudio Version: {torchaudio.__version__}")
    logger.info(f"PyTorch Metrics Version: {torchmetrics.__version__}")
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")
    logger.info(f"CUDA Version: {torch.version.cuda}")
    logger.info(f"Available GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        logger.info(f"\tGPU {i}: {torch.cuda.get_device_name(i)}")


def init_logger(
    tensorboard_use: bool = True,
    tensorboard_dir: Path = Path(".logs/tensorboard"),
    experiment_name: str = "pFedMARL",
    run_name: str = "default",
    model_dir: Path = Path(".logs/models"),
    log_dir: Path = Path(".logs/logging"),
    config_path: Path | None = None,
    parent_id: str | None = None,
    client_id: str | int | None = None,
    custom_tags: dict | None = None,
    mlflow_use: bool = False,
    mlflow_uri: str = "",
    mlflow_log_model: bool = False,
    log_system_metrics: bool = False,
    dagshub_use: bool = False,
    dagshub_owner: str = "",
    dagshub_repo: str = "",
    dagshub_token: str = "",
    dvc_use: bool = False,
    dvc_dir: Path = Path(".logs/dvc"),
    study_name: str | None = None,
    optuna_store: str | Path = "",
    train: bool = True,
    run_id: str | None = None,
    **kwargs,
):
    logger.info(f"Init Logger for {client_id if client_id is not None else 'Server'}")

    prefix = "train" if train else "test"

    version = (config_path.stem + "." + run_name) if config_path else run_name

    # Check for existing experiment versions
    tb_version_path = tensorboard_dir / experiment_name
    search_str = "*" + version + "_v*"
    experiments = list(tb_version_path.glob(search_str)) if tb_version_path.exists() else []

    if len(experiments) > 0:
        version_number = max(
            [
                int(str(experiment).split("_")[-2].replace("v", ""))
                for experiment in experiments
            ]
        )
        version_number += 1
    else:
        version_number = 0

    version = version + f"_v{version_number}" + f"_{prefix}"
    version = (
        version + "/client_" + str(client_id) if client_id is not None else version
    )

    # Init TensorBoard logger
    if tensorboard_use:
        tb_logger = L.pytorch.loggers.TensorBoardLogger(
            save_dir=tensorboard_dir,
            name=experiment_name,
            version=version,
            default_hp_metric=False,
        )
    else:
        tb_logger = None

    # Init MLflow logger (optional)
    mlflow_logger = None
    if mlflow_use:
        try:
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)

            mlflow_version = version
            mlflow_version = (
                mlflow_version + "_client_" + str(client_id)
                if client_id is not None
                else mlflow_version
            )

            tags = {}
            if tb_logger is not None:
                tags["tb_version"] = str(tb_logger.version)
            tags["mlflow_version"] = mlflow_version
            if config_path:
                tags["config"] = config_path.stem
            if custom_tags is not None:
                tags.update(custom_tags)

            if mlflow.active_run() is not None:
                mlflow.end_run()

            mlflow.start_run(
                run_name=mlflow_version,
                experiment_id=_get_or_create_experiment_id(experiment_name),
                tags=tags,
                nested=True if parent_id is not None else False,
                parent_run_id=parent_id,
                run_id=run_id,
                log_system_metrics=log_system_metrics,
            )

            mlflow_logger = L.pytorch.loggers.MLFlowLogger(
                experiment_name=experiment_name,
                run_name=mlflow_version,
                tracking_uri=mlflow_uri,
                tags=tags,
                log_model=mlflow_log_model if train else False,
                synchronous=False,
                run_id=mlflow.active_run().info.run_id,
            )
        except ImportError:
            logger.warning("MLflow not installed, skipping MLflow logging.")

    model_version = tb_logger.version if tb_logger is not None else version
    model_checkpoint_path = model_dir / f"version_{model_version}"

    if tb_logger is not None:
        logger.info(f"Tensorboard: {tb_logger.log_dir}")
        logger.info(
            f"Open with: tensorboard --logdir {str(Path(tb_logger.log_dir).parent)} --port 6007 --host 0.0.0.0"
        )

    logger.info(f"Models: {model_checkpoint_path}")

    logger_list = [
        lgr for lgr in [tb_logger, mlflow_logger] if lgr is not None
    ]

    return logger_list, model_checkpoint_path


def _get_or_create_experiment_id(name):
    import mlflow

    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        return mlflow.create_experiment(name)
    return exp.experiment_id


def flatten_dict(dd, separator="_", prefix=""):
    flattened = {}
    for k, v in dd.items():
        if isinstance(v, dict):
            flattened.update(flatten_dict(v, separator, prefix + k + separator))
        elif isinstance(v, list):
            for i, element in enumerate(v):
                try:
                    flattened.update(
                        flatten_dict(
                            element,
                            separator,
                            prefix + k + separator + str(i) + separator,
                        )
                    )
                except:
                    logger.warning(
                        f"Serialization Error in {prefix + k + separator + str(i)}"
                    )
        elif isinstance(v, Path):
            flattened[prefix + k] = str(v)
        elif isinstance(v, type):
            flattened[prefix + k] = v.__name__
        elif isinstance(v, Enum):
            flattened[prefix + k] = v.value
        else:
            flattened[prefix + k] = v
    return flattened


def merge_dict_list(dict_list: list[dict], remove_prefix: bool = True) -> dict:
    results = {}
    for result in dict_list:
        for key, value in result.items():
            key = key.split("/", 1)[1:][0] if remove_prefix else key
            if key not in results:
                results[key] = []
            results[key].append(value)
    for key, value in results.items():
        results[key] = float(
            np.mean(value)
            if isinstance(value[0], (int, float, np.ndarray))
            else value.mean()
        )
    return results


def end_run():
    try:
        import mlflow

        mlflow.flush_async_logging()
        while mlflow.active_run() is not None:
            logger.info(f"Ending run {mlflow.active_run().info.run_name}")
            mlflow.end_run()
    except ImportError:
        pass

    logger.info("Run finished.")
