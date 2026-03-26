# Federated Learning Client
import copy
import logging
import random
from pathlib import Path

import lightning as L
import numpy as np
import torch
import torchinfo
from lightning.pytorch.utilities import disable_possible_user_warnings

from config.pydentic_definition import ConfigModel
from models.base_model import BaseModel
from utils.fl_utils import aggregate, copy_, subtract_
from utils.lightning_utils import init_callbacks_plugins, init_trainer
from utils.logger import flatten_dict, init_logger
from utils.model_utils import init_weights


class Device:
    def __init__(
        self,
        config: ConfigModel,
        parent_id: str | None = None,
        client_id: int | None = None,
        device_name: str | None = None,
        tags: dict | None = None,
        fast: bool = False,
        verbose: bool = False,
        progress_bar: bool = True,
        enable_model_summary: bool = False,
        reset_trainer_on_fit: bool = True,
    ):
        self.client_id = client_id
        self.device_name = device_name
        self.config = config
        self.fast = fast
        self.verbose = verbose
        self.enable_model_summary = enable_model_summary

        self.reset_trainer_on_fit = reset_trainer_on_fit
        self.tags = tags if tags is not None else {}

        self.init_seeds()

        if progress_bar:
            self.config.trainer.enable_progress_bar = True
        else:
            self.config.trainer.enable_progress_bar = False

        self.init_logger(parent_id=parent_id, tags=tags)

        self.latest_model_path = (
            self.config.logger.model_dir
            / f"{self.device_name}"
            / "latest"
            / "model.ckpt"
        )

    @property
    def metrics(self):
        results = self.trainer.callback_metrics

        # Convert dict of tensors to dict of value using lambda
        results = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in results.items()
        }

        return [results]

    def reset(self, model_dict: dict[str, torch.Tensor]):
        """Reset the device to its initial state."""
        self.load_model(model_dict, reset=True)

        self.global_model = copy.deepcopy(self.W)
        self.local_model = copy.deepcopy(self.W)

        self.model.fl_round = 0
        self.model.overall_epoch = 0

        if hasattr(self, "trainer"):
            self.trainer.fit_loop.epoch_progress.reset()

        self.logger.info("Device reset to initial state.")

    def init_variables(self):
        self.validation_loss_after_training = torch.tensor([0.0])
        self.W = self.get_model()
        self.W_old = self.get_model()
        self.dW = {key: torch.zeros_like(value) for key, value in dict(self.W).items()}

        self.model_l2_norm = {
            k: torch.zeros(1)
            for k, v in self.model.state_dict().items()
            if v.dtype == torch.float
        }

        # Ditto specific attributes
        self.global_model = copy.deepcopy(self.W)
        self.local_model = copy.deepcopy(self.W)

    def init_trainable(
        self,
        extra_callbacks: list | None = None,
        data_module: L.LightningDataModule | None = None,
        label_names: list[str] | None = None,
    ):
        if not self.fast:
            self.init_callbacks_plugins(extra_callbacks=extra_callbacks)

        self.init_trainer()

        self.init_data(data_module)

        self.init_model(label_names=label_names)

    def init_seeds(self, seed: int | None = None):
        seed = seed or self.config.seed

        # Setting the seed
        L.seed_everything(seed, workers=True, verbose=self.verbose)
        torch.set_float32_matmul_precision("high")  # 'highest', 'high', 'medium', 'low'
        # torch.backends.cudnn.deterministic = True
        # torch.use_deterministic_algorithms = True
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    def init_logger(
        self,
        parent_id: str | None = None,
        tags: dict | None = None,
    ):
        logger_name = (
            "fl.client" + str(self.client_id) + "." + __name__
            if self.client_id is not None
            else "fl.server." + __name__
        )
        self.logger = logging.getLogger(logger_name)

        if not self.verbose:
            self.logger.setLevel(logging.ERROR)
            disable_possible_user_warnings()

        if self.fast:
            self.verbose = False
            self.config.trainer.enable_checkpointing = False
            self.config.trainer.log_every_n_steps = 0
            self.logger_list = [
                L.pytorch.loggers.logger.DummyLogger(),
            ]
            self.model_checkpoint_path = None
            self.callbacks = []
            self.plugins = []
        else:
            self.logger_list, self.model_checkpoint_path = init_logger(
                **self.config.logger.model_dump(),
                config_path=self.config.config_path,
                parent_id=parent_id,
                client_id=self.client_id,
                custom_tags=tags if tags is not None else self.tags,
            )

        return self.logger_list, self.model_checkpoint_path

    def init_callbacks_plugins(
        self, extra_callbacks: list | None = None, extra_plugins: list | None = None
    ):
        self.logger.info("Initializing Trainer callbacks and plugins")
        self.callbacks, self.plugins = init_callbacks_plugins(
            **self.config.callback.model_dump(),
            model_checkpoint_path=self.model_checkpoint_path,
            extra_callbacks=extra_callbacks,
            extra_plugins=extra_plugins,
        )

        return self.callbacks, self.plugins

    def init_trainer(self, enable_model_summary: bool = False):
        # Initialize a trainer
        self.logger.info("Initializing Trainer")

        self.trainer = init_trainer(
            self.callbacks,
            self.plugins,
            self.logger_list,
            **self.config.trainer.model_dump(),
            enable_model_summary=enable_model_summary,
        )

        return self.trainer

    def init_data(self, data_module: L.LightningDataModule | None = None):
        # Get the dataset
        self.logger.info("Initializing Data Set")
        self.data_module = data_module
        self.data_module.prepare_data()

        return self.data_module

    def get_feature_dim(self):
        self.logger.info("Preparing Test Data")
        self.data_module.setup(stage="test")

        if self.data_module.preprocessor is None:
            input_size = self.config.network.network_class.get_feature_dim(
                next(iter(list(self.data_module.test_dataloader().values())[0]))[0][0],
                self.config.feature.model_dump(),
            )
        else:
            input_size = next(
                iter(list(self.data_module.test_dataloader().values())[0])
            )[0][0].shape
        self.logger.info(f"Feature size: {input_size}")

        return input_size

    def get_input_dim(self):
        self.logger.info("Preparing Test Data")
        self.data_module.setup(stage="test")

        input_size = next(iter(list(self.data_module.test_dataloader().values())[0]))[
            0
        ][0].shape
        self.logger.info(f"Input size: {input_size}")

        return input_size

    def init_model(self, label_names: dict[str, int] | None = None):
        input_size = self.get_input_dim()
        feature_size = self.get_feature_dim()

        if label_names is not None:
            # Update label_index for classifiers
            for idx, classifier_config in enumerate(
                self.config.network.heads.classifiers
            ):
                if classifier_config.label_name not in label_names:
                    raise ValueError(
                        f"Label name '{classifier_config.label_name}' not found in label names"
                    )

                classifier_config.num_classes = label_names[
                    classifier_config.label_name
                ]
                classifier_config.label_index = list(label_names).index(
                    classifier_config.label_name
                )

        self.logger.info("Initializing Model")
        # TODO: No class should be passed, as it leads to logging issues
        self.model: BaseModel = self.config.network.network_class(
            input_dim=feature_size,
            epochs=self.config.trainer.max_epochs,
            total_epochs=self.config.fl.max_rounds * self.config.trainer.max_epochs,
            addon_algorithms=self.config.addons.model_dump(),
            **self.config.network.network_params.model_dump(),
            single_dataset=False if len(self.data_module.test_datasets) > 1 else True,
            classifiers=list(
                map(
                    lambda x: x.model_dump() if not isinstance(x, dict) else x,
                    self.config.network.heads.classifiers,
                )
            ),
            feature_extractor_config=self.config.feature.model_dump(),
            label_names=label_names,
            use_preprocessing=self.config.data.preprocessor.use_preprocessing,
        )

        if self.client_id is None and self.enable_model_summary:
            if self.config.logger.tensorboard_use and len(self.logger_list) > 0:
                self.logger_list[0].log_graph(
                    self.model,
                    torch.zeros(
                        (self.config.network.network_params.batch_size, *input_size)
                    ),
                )

            self.get_summary(self.model.feature_extractor)

            x, y = self.model.feature_forward(
                next(iter(list(self.data_module.test_dataloader().values())[0]))[0].to(
                    self.model.device
                )
            )

            self.get_summary(self.model, input_size=x[0].shape)

        self.init_variables()

    def reset_parameters(self):
        self.model.apply(init_weights)
        self.sync_active_to_W()

    def get_model(
        self,
        remove_keys: list = [
            "num_batches_tracked",
            # "running_mean", # Do not comment in
            # "running_var",
            "feature_extractor",
        ],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        # Get model weights and states
        W = {
            k: v.detach().cpu().data.clone() for k, v in self.model.state_dict().items()
        }

        # Update required gradients
        for key, value in self.model.named_parameters():
            W[key].requires_grad = value.requires_grad

        # Remove states that should not be averaged
        W = {k: v for k, v in W.items() if not any(map(k.__contains__, remove_keys))}

        return W

    def load_model(self, model_dict: dict[str, torch.Tensor], reset=False):
        model_dict = {k: v.detach().cpu().data.clone() for k, v in model_dict.items()}

        for key, value in self.model.named_parameters():
            model_dict[key].requires_grad = value.requires_grad

        missing_keys, unexpected_keys = self.model.load_state_dict(
            model_dict, strict=False
        )
        self.sync_active_to_W()

        if reset:
            self.init_variables()

    def sync_W_to_active(self, W: dict[str, torch.Tensor] | None = None):
        if W is not None:
            self.W = W
        self.load_model(self.W)
        return self.W

    def sync_active_to_W(self):
        self.W = self.get_model()
        return self.W

    def save_old_model(self):
        self.sync_active_to_W()
        copy_(target=self.W_old, source=self.W)
        return self.W_old

    def load_old_model(self):
        """Reset weights to state before training cycle."""
        copy_(target=self.W, source=self.W_old)
        self.load_model(self.W_old)
        return self.W

    def get_model_update(self, **kwargs) -> dict[str, torch.Tensor]:
        subtract_(target=self.dW, minuend=self.W, subtrahend=self.W_old)
        return self.dW

    def add_model_update(
        self,
        update: dict[str, torch.Tensor],
        weight: float = 1.0,
        target: dict[str, torch.Tensor] | None = None,
        remove_keys: list = [
            "num_batches_tracked",
            # "running_mean",
            # "running_var",
            "feature_extractor",
        ],
    ) -> dict[str, torch.Tensor]:
        target = target or self.W

        update = {
            k: v for k, v in update.items() if not any(map(k.__contains__, remove_keys))
        }

        for key, value in update.items():
            target[key].data += weight * value.data.clone()

        return target

    def aggregate(
        self,
        target: dict,
        sources: list[dict],
        source_weights: torch.Tensor,
        normalize_weights: bool = True,
        is_gradient_update: bool = True,
        remove_keys=[
            "num_batches_tracked",
            # "running_mean",
            # "running_var",
            "feature_extractor",
        ],
    ) -> dict:
        aggregate(
            target=target,
            sources=sources,
            weights=source_weights,
            is_gradient_update=is_gradient_update,
            normalize_weights=normalize_weights,
            remove_keys=remove_keys,
        )

        return target

    def get_update_norm(self):
        raise NotImplementedError

    def get_summary(
        self,
        model,
        input_size: tuple | None = None,
        input_data: torch.Tensor | None = None,
    ):
        torchinfo.summary(
            model,
            input_size=tuple(
                [self.config.network.network_params.batch_size] + list(input_size)
            )
            if input_size is not None
            else None,
            input_data=next(iter(list(self.data_module.test_dataloader().values())[0]))[
                0
            ].to(self.model.device)
            if input_size is None
            else input_data,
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

    def get_logger(self, logger_type: str = "mlflow"):
        for current_logger in self.logger_list:
            if logger_type == "mlflow":
                if hasattr(current_logger, "run_id"):
                    return current_logger
            elif logger_type == "tensorboard":
                if hasattr(current_logger, "log_dir"):
                    return current_logger
            else:
                raise ValueError(
                    f"Logger type '{logger_type}' is not supported. Please use 'mlflow' or 'tensorboard'."
                )

        return L.pytorch.loggers.logger.DummyLogger()

    def get_run_id(self):
        # Log model
        # logger.info("Logging model")
        run_id = None
        for mlflow_logger in self.logger_list:
            if hasattr(mlflow_logger, "run_id"):
                run_id = mlflow_logger.run_id
                # log_model(self.model, self.config, mlflow_logger.run_id)

        # end_run()

        return run_id

    def log_hparams(self, results: dict):
        hparam_dict = flatten_dict(self.config.model_dump())
        metric_dict = flatten_dict(results, prefix="hp/")

        self.get_logger(logger_type="mlflow").log_metrics(metric_dict)
        self.get_logger(logger_type="mlflow").log_hyperparams(hparam_dict)

        self.get_logger(logger_type="tensorboard").log_hyperparams(
            hparam_dict,
            metrics=metric_dict,
        )

    def merge_dict_list(self, dict_list: list[list[dict]]):
        results = {}
        for client_result in dict_list:
            for result in client_result:
                for key, value in result.items():
                    if key not in results:
                        results[key] = []
                    results[key].append(value)
        # Mean of all results
        for key, value in results.items():
            results[key] = np.mean(value)

        return results

    def get_model_path(self, checkpoint_type: str = "best") -> Path | None:
        if not self.trainer.checkpoint_callback:
            return None
        if checkpoint_type == "best":
            return self.trainer.checkpoint_callback.best_model_path
        elif checkpoint_type == "latest":
            return self.trainer.checkpoint_callback.latest_model_path
        return None

    def validate(
        self,
        step: int | None = None,
        epoch: int | None = None,
        log: bool = True,
        verbose: bool | None = None,
        data_module: L.LightningDataModule | None = None,
    ):
        if verbose is None:
            verbose = self.verbose

        if step is not None:
            self.trainer.fit_loop.epoch_loop.automatic_optimization.optim_progress.optimizer.step.current.completed = step
            self.trainer.fit_loop.epoch_loop.automatic_optimization.optim_progress.optimizer.step.total.completed = step
        if epoch is not None:
            self.trainer.fit_loop.epoch_progress.current.started = epoch
            self.trainer.fit_loop.epoch_progress.current.processed = epoch
            self.trainer.fit_loop.epoch_progress.current.completed = epoch
            self.trainer.fit_loop.epoch_progress.total.completed = epoch

        self.model.enable_logging = log
        results = self.trainer.validate(
            datamodule=data_module or self.data_module,
            model=self.model,
            verbose=verbose,
        )
        self.model.enable_logging = True

        return results

    def test(
        self,
        verbose: bool | None = None,
        data_module: L.LightningDataModule | None = None,
    ):
        if verbose is None:
            verbose = self.verbose

        return self.trainer.test(
            datamodule=data_module or self.data_module,
            model=self.model,
            verbose=verbose,
        )

    def fit(
        self,
        checkpoint: Path | None = None,
        fl_mode: bool = False,
        verbose: bool | None = None,
    ):
        if fl_mode:
            # Save the model before training
            self.sync_W_to_active()
            self.save_old_model()

            if checkpoint is not None and checkpoint.exists():
                self.logger.info(f"Loading model from {checkpoint}")
                state_dict = torch.load(
                    checkpoint, map_location="cpu", weights_only=False
                )
                self.W_old = (
                    state_dict["state_dict"]
                    if "state_dict" in state_dict
                    else state_dict
                )

        if self.reset_trainer_on_fit:
            self.trainer.fit_loop.epoch_progress.reset()
            self.model.fl_round += 1

        # Train the model
        self.trainer.fit(
            self.model,
            datamodule=self.data_module,
            ckpt_path=checkpoint,
        )

        if fl_mode:
            self.sync_active_to_W()
            self.get_model_update()

            self.validation_loss_after_training = torch.tensor(
                [self.metrics[0]["val/loss"]]
            )
            self.validation_losses_after_training = self.model.validation_losses

        return self.metrics
