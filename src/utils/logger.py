import logging
from enum import Enum
from pathlib import Path

import lightning as L
import numpy as np
import torch
import torchaudio
import torchinfo
import torchmetrics
import torchvision

try:
    import mlflow
except ModuleNotFoundError:
    mlflow = None

logger = logging.getLogger("config." + __name__)

# logging_config.py
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    # ─── FORMATTERS ──────────────────────────────────────────
    "formatters": {
        "standard": {
            "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    # ─── HANDLERS ────────────────────────────────────────────
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "level": "INFO",
        },
    },
    # ─── ROOT + LIBRARY LOGGERS ─────────────────────────────
    "root": {  # <- everything ends up here
        "handlers": ["console"],
        "level": "ERROR",
    },
    "loggers": {
        # make uvicorn & fastapi reuse the same formatter
        "uvicorn": {"level": "WARNING", "handlers": ["console"], "propagate": False},
        "uvicorn.error": {
            "level": "WARNING",
            "handlers": ["console"],
            "propagate": False,
        },
        "uvicorn.access": {
            "level": "WARNING",
            "handlers": ["console"],
            "propagate": False,
        },
        "httpx": {
            "level": "WARNING",
            "handlers": ["console"],
            "propagate": False,
        },
        # PyTorch‑Lightning (already uses std. logging)
        "lightning.pytorch": {
            "level": "WARNING",
            "handlers": ["console"],
            "propagate": False,
        },
        # bring tqdm into the fold (see §4)
        "tqdm": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "algorithm": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "data": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "config": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "loader": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "environment": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "model": {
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
    logger.info(
        f"MLFlow Version: {mlflow.__version__ if mlflow is not None else 'not installed'}"
    )
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")
    logger.info(f"CUDA Version: {torch.version.cuda}")
    logger.info(f"Available GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        logger.info(f"\tGPU {i}: {torch.cuda.get_device_name(i)}")


def get_or_create_experiment_id(name):
    if mlflow is None:
        raise ModuleNotFoundError("mlflow is required for MLflow logging")
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name)
        return exp_id
    return exp.experiment_id


def init_logger(
    mlflow_use: bool,
    mlflow_uri: str,
    mlflow_log_model: bool,
    tensorboard_use: bool,
    tensorboard_dir: Path,
    experiment_name: str,
    run_name: str,
    model_dir: Path,
    log_dir: Path,
    config_path: Path,
    train: bool = True,
    run_id: str | None = None,
    parent_id: str | None = None,
    client_id: str | int | None = None,
    custom_tags: dict | None = None,
    log_system_metrics: bool = False,
    **kwargs,
):
    logger.info(f"Init Logger for {client_id if client_id is not None else 'Server'}")

    if mlflow is not None:
        mlflow.set_tracking_uri(mlflow_uri)

    prefix = "train" if train else "test"

    version = config_path.stem + "." + run_name

    # check if a folder exists that starts with the version name
    tb_version_path = tensorboard_dir / experiment_name
    search_str = "*" + version + "_v*"

    experiments = list(tb_version_path.glob(search_str))

    # Get latest experiment version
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

    # Init Loggers
    if tensorboard_use:
        tb_logger = L.pytorch.loggers.TensorBoardLogger(
            save_dir=tensorboard_dir,
            name=experiment_name,
            version=version,
            default_hp_metric=False,
        )
        if version is None:
            version_number = tb_logger.version
    else:
        tb_logger = None

    if mlflow_use:
        if mlflow is None:
            raise ModuleNotFoundError("mlflow is required when mlflow_use=True")

        all_runs = mlflow.search_runs(
            experiment_names=[experiment_name],
            filter_string=f"tags.mlflow.runName ILIKE '%{config_path.stem}%'",
        )

        if parent_id is not None:
            run = mlflow.get_run(parent_id)

            if run.info.status == "RUNNING":
                if (
                    mlflow.active_run() is not None
                    and mlflow.active_run().info.run_id != parent_id
                ):
                    logging.warning("Parent run is not the active run.")
                    while mlflow.active_run().info.run_id != parent_id:
                        mlflow.end_run()
                    mlflow.end_run()
                else:
                    mlflow.end_run()

            mlflow.start_run(run_id=run.info.run_id)

            mlflow_version = run.data.tags["mlflow.runName"]
        else:
            mlflow_version_number = len(all_runs)

            # mlflow_version = f"{config_path.stem}.{run_name}_v{mlflow_version_number}"
            mlflow_version = version

        mlflow_version = (
            mlflow_version + "_client_" + str(client_id)
            if client_id is not None
            else mlflow_version
        )

        tags = {
            "tb_version": str(tb_logger.version),
            "mlflow_version": mlflow_version,
            "config": config_path.stem,
        }

        if custom_tags is not None:
            tags.update(custom_tags)

        if log_system_metrics:
            mlflow.enable_system_metrics_logging()

        mlflow.pytorch.autolog(
            log_models=mlflow_log_model if train else False,
            checkpoint_monitor="val/loss",
            checkpoint=mlflow_log_model if train else False,
        )

        # mlflow_client = mlflow.tracking.MlflowClient(config.logger.mlflow_uri)
        # mlflow_client.search_experiments()
        # mlflow.search_runs(search_all_experiments=True)

        # Check if a run is already active
        if mlflow.active_run() is not None:
            logging.warning("A run is already active.")
            while mlflow.active_run().info.run_id != parent_id:
                mlflow.end_run()
            mlflow.end_run()

        mlflow.start_run(
            run_name=mlflow_version,
            experiment_id=get_or_create_experiment_id(experiment_name),
            tags=tags,
            nested=True if parent_id is not None else False,
            parent_run_id=parent_id,
            run_id=run_id,
            description=None,
            log_system_metrics=log_system_metrics,
        )

        mlflow_logger = L.pytorch.loggers.MLFlowLogger(
            experiment_name=experiment_name,
            run_name=mlflow_version,
            tracking_uri=mlflow_uri,
            # save_dir=config.logger.mlflow_save_dir,
            tags=tags,
            log_model=mlflow_log_model
            if train
            else False,  # Error: Request Entity Too Large
            synchronous=False,
            # run_id=run_id
            run_id=mlflow.active_run().info.run_id,
        )
        mlflow_logger.experiment.log_artifact(
            local_path=config_path,
            artifact_path="config",
            run_id=mlflow_logger.run_id,
        )
        mlflow.end_run()
    else:
        mlflow_logger = None

    model_version = tb_logger.version if tb_logger is not None else version

    model_checkpoint_path = model_dir / f"version_{model_version}"

    # Print logger path
    if tb_logger is not None:
        logger.info(f"Tensorboard: {tb_logger.log_dir}")
        logger.info(
            f"Open with: tensorboard --logdir {str(Path(tb_logger.log_dir).parent)} --port 6007 --host 0.0.0.0"
        )
    else:
        logger.info("Tensorboard: Disabled")

    if mlflow_logger is not None:
        logger.info(f"MLFlow: {mlflow_logger._tracking_uri}")
        if mlflow_logger._tracking_uri.startswith("file://"):
            logger.info(
                f"Open with: mlflow ui --backend-store-uri {mlflow_logger._tracking_uri} --port 8080 --host 0.0.0.0"
            )
    else:
        logger.info("MLFlow: Disabled")

    logger.info(f"Models: {model_checkpoint_path}")

    logger_list = [logger for logger in [tb_logger, mlflow_logger] if logger is not None]

    return logger_list, model_checkpoint_path


def get_summary(
    model,
    batch_size: int | None = None,
    input_size: tuple | None = None,
    input_data: torch.Tensor | None = None,
):
    torchinfo.summary(
        model,
        input_size=tuple([batch_size] + list(input_size))
        if input_size is not None
        else None,
        input_data=input_data if input_size is None else None,
        depth=10,
        col_names=(
            "input_size",
            "output_size",
            "num_params",
            "params_percent",
            "kernel_size",
            "mult_adds",
            "trainable",
        ),
        verbose=1,
    )


def log_model(model, config, run_id, machine_index=None, scripted=False):
    if not config.logger.mlflow_log_model:
        logger.info("Model logging is disabled.")
        return
    if mlflow is None:
        logger.warning("MLflow is not installed. Skipping model logging.")
        return

    machine_name = (
        "_" + config.dataset.dataset_params.machines[machine_index].name.value
        if machine_index is not None
        else ""
    )

    registered_model = mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        registered_model_name=config.network.network_class.__name__ + machine_name,
        run_id=run_id,
    )

    if scripted:
        scripted_pytorch_model = torch.jit.script(model)
        mlflow.pytorch.log_model(scripted_pytorch_model, "scripted_model")


def flatten_dict(dd, separator="_", prefix=""):
    flattened = {}
    for k, v in dd.items():
        if isinstance(v, dict):
            flattened.update(flatten_dict(v, separator, prefix + k + separator))
        elif isinstance(v, list):
            for i, element in enumerate(v):
                try:
                    # if isinstance(element, dict):
                    flattened.update(
                        flatten_dict(
                            element,
                            separator,
                            prefix + k + separator + str(i) + separator,
                        )
                    )
                    # else:
                    #     flattened[prefix + k + separator + str(i)] = element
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
            # Check if string starts with prefix
            key = key.split("/", 1)[1:][0] if remove_prefix else key

            if key not in results:
                results[key] = []
            results[key].append(value)
    # Mean of all results
    for key, value in results.items():
        results[key] = float(
            np.mean(value)
            if isinstance(value[0], (int, float, np.ndarray))
            else value.mean()
        )

    return results


def end_run():
    if mlflow is None:
        logger.info("MLflow is not installed. No run to end.")
        return

    # Stuck, waiting for the process to finish
    # mlflow.flush_artifact_async_logging()
    mlflow.flush_async_logging()

    # End all runs
    while mlflow.active_run() is not None:
        logger.info(f"Ending run {mlflow.active_run().info.run_name}")
        mlflow.end_run()

    logger.info("Run finished.")
    logger.info("")
    logger.info("")
