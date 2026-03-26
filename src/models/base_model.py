import abc
import copy
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.addons_model import AddonsModel
from models.ae.ae_layer import AEClassificationHead
from models.base.feature.identity_feature import Identity
from utils.tb_logger import plot_tb_reconstruction

logger = logging.getLogger("model." + __name__)

# Hooks https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#hooks


class BaseModel(L.LightningModule):
    def __init__(
        self,
        input_dim: tuple,
        module_params: dict,
        epochs: int,
        total_epochs: int | None = None,
        lr: float = 0.001,
        batch_size: int = 32,
        norm_pix_loss: bool = False,
        log_projector: bool = False,
        classifiers: dict = None,
        feature_extractor_config: dict = None,
        addon_algorithms: list[dict[str, Any]] | None = None,
        label_names: list[str] | None = None,
        reduce_test_samples: bool = False,
        use_preprocessing: bool = False,
        plot_reconstruction: bool = False,
        use_mask_loss: bool = True,
        ditto_manual: bool = False,
        ditto_lambda: float | None = None,
        use_test_memmap: bool = True,
        **kwargs,
    ):
        super().__init__()

        self.save_hyperparameters()

        # Autoencoder Network

        # Attributes for training
        self.input_dim = input_dim
        self.batch_size = batch_size
        self.epochs = epochs
        self.use_mask_loss = use_mask_loss
        self.classifiers = classifiers
        self.fl_round = 0
        self.overall_epoch = 0
        self.total_epochs = total_epochs if total_epochs is not None else epochs

        self.lr = lr
        self.norm_pix_loss = norm_pix_loss
        self.log_projector = log_projector

        # Regularization
        # Use manual optimization for Ditto. Requires calling optimizer.step() and .backward() explicitly
        self.automatic_optimization = not ditto_manual
        self.ditto_manual = ditto_manual
        self.ditto_lambda = ditto_lambda

        # Just forwards the input
        self.module_params = module_params
        self.feature_extractor_config = feature_extractor_config
        self.use_preprocessing = use_preprocessing
        self.plot_reconstruction = plot_reconstruction
        self.use_test_memmap = use_test_memmap

        self.dataloader_idx = 0
        if self.use_test_memmap:
            self.latent_features = None
            self.recon_diffs = None
        else:
            self.latent_features = []
            self.recon_diffs = []
        self.latent_labels = {}
        self.classification_heads = nn.ModuleList()

        if label_names is not None:
            for label_name in label_names:
                self.latent_labels[label_name] = np.array([])
        elif self.classifiers is not None:
            for classifier in self.classifiers:
                self.latent_labels[classifier["label_name"]] = np.array([])

        addon_algorithms = addon_algorithms or []
        self.addon_algorithms = [
            algorithm.get_class_object()(**algorithm.model_dump())
            for algorithm in AddonsModel(**addon_algorithms).algorithms
        ]
        self.reduce_test_samples = reduce_test_samples

        self.model = None

        self.feature_extractor = Identity()

        if not self.use_preprocessing:
            self.feature_extractor = self.get_feature_extractor(
                feature_extractor_config=self.feature_extractor_config
            )

        self.audio_augment = Identity()
        self.feature_augment = Identity()
        self.augment_probability = 0
        self.feature_post_processor = torch.nn.Identity()

        self.enable_logging = True

        self._global_step = 0

    @property
    def global_step(self):
        try:
            self.trainer
            return super().global_step
        except RuntimeError:
            return self._global_step

    @global_step.setter
    def global_step(self, value):
        try:
            self.trainer.fit_loop.epoch_loop.manual_optimization.optim_step_progress.total.completed = value
            self.trainer.fit_loop.epoch_loop.automatic_optimization.optim_progress.optimizer.step.total.completed = value
            self.trainer.fit_loop.epoch_loop._batches_that_stepped = value
        except RuntimeError:
            self._global_step = value

    def set_global_step(self, device: L.LightningDataModule):
        value = device.global_step
        try:
            self.global_step = value
            self.trainer.fit_loop.epoch_progress = (
                device.trainer.fit_loop.epoch_progress
            )
            self.trainer.fit_loop.epoch_loop.batch_progress = (
                device.trainer.fit_loop.epoch_loop.batch_progress
            )
            self.trainer.fit_loop.epoch_loop.val_loop.batch_progress = (
                device.trainer.fit_loop.epoch_loop.val_loop.batch_progress
            )
        except RuntimeError:
            pass

    def init_classification_heads(self, latent_dim):
        if self.classifiers is not None:
            for classifier in self.classifiers:
                self.classification_heads.append(
                    AEClassificationHead(
                        latent_dim,
                        **classifier,
                    )
                )

    def init_memmap_storage(self, feature_dimension):
        # Temporary path for memmap storage
        memmap_path = Path(tempfile.mkdtemp()) / "storage.mmap"
        memmap = np.require(
            np.memmap(
                memmap_path,
                dtype="float32",
                mode="w+",
                shape=(1, *list(feature_dimension)),
            ),
            requirements=["O"],
        )
        memmap.filename = str(memmap_path)
        return memmap

    @torch.no_grad()
    def log_prox(self):
        if not hasattr(self, "global_model") or self.global_model is None:
            return

        prox_norm2 = 0.0
        grad_norm2 = 0.0
        for name, p in self.named_parameters():
            if p.grad is None:
                continue
            g = self.global_model[name].to(p.device)
            prox = self.ditto_lambda * (p - g)
            prox_norm2 += prox.pow(2).sum()
            grad_norm2 += p.grad.pow(2).sum()
        ratio = (prox_norm2.sqrt() / (grad_norm2.sqrt() + 1e-12)).item()
        self.log("model/prox_over_grad", ratio, prog_bar=False)

    @torch.no_grad()
    def local_ditto(self, manual_step: bool = False):
        """
        Initialize any regularization methods here.
        This can include weight decay, dropout, etc.
        """
        if not hasattr(self, "global_model") or self.global_model is None:
            return
        if self.ditto_lambda is None or self.ditto_lambda == 0:
            return

        ditto_lr = self.optimizers().param_groups[0]["lr"]

        # Ditto regularization update for local model parameters
        for layer_name, param in self.named_parameters():
            global_param = self.global_model[layer_name].to(param.device)
            if param.grad is None:
                continue
            if manual_step:
                eff_grad = param.grad + self.ditto_lambda * (param - global_param)
                param.add_(eff_grad, alpha=-ditto_lr)  # p - lr * [ ∇f + λ (p - g) ]
            else:
                param.grad.add_(
                    self.ditto_lambda * (param.detach() - global_param)
                )  # ∇f + λ (p - g)

        self.log("model/ditto_lambda", self.ditto_lambda, prog_bar=False)
        self.log("model/ditto_lr", ditto_lr, prog_bar=False)
        # self.log_prox()

    def local_ditto_loss(self):
        """
        Ditto regularization loss for local model parameters
        """
        if not hasattr(self, "global_model") or self.global_model is None:
            return 0.0
        if self.ditto_lambda is None or self.ditto_lambda == 0:
            return 0.0

        ditto_loss = 0.0

        for layer_name, param in self.named_parameters():
            global_param = self.global_model[layer_name].to(param.device)
            # ditto_loss += ((param - global_param) ** 2).sum()
            ditto_loss += torch.nn.functional.mse_loss(
                param, global_param, reduction="sum"
            )  # ||p - g||^2

        ditto_loss = 0.5 * self.ditto_lambda * ditto_loss

        self.log("model/ditto_lambda", self.ditto_lambda, prog_bar=False)
        self.log("model/ditto_loss", ditto_loss, prog_bar=False)

        return ditto_loss

    def feature_forward(self, x, y=None, shuffle=True):
        x, y = self.feature_extractor(x, y, shuffle=shuffle)
        x = self.feature_post_processor(x)
        return x, y

    @classmethod
    @abc.abstractmethod
    def get_feature_extractor(cls, feature_extractor_config: dict | None) -> nn.Module:
        raise NotImplementedError

    @classmethod
    def get_feature_dim(cls, x, feature_extractor_config):
        feature_extractor = cls.get_feature_extractor(
            feature_extractor_config=feature_extractor_config
        )
        feature_extractor = feature_extractor.to(x.device)
        x = x.unsqueeze(0)
        x, _ = feature_extractor(x)
        x = x.squeeze(0)
        return x.shape

    def forward(self, x, y=None):
        x_hat, z = self.model(x)
        mask = None

        predictions = []
        for classifier in self.classification_heads:
            predictions.append(classifier(z))

        return x, z, mask, [x_hat] + predictions

    def loss_recon_forward(self, x, x_hat, mask=None):
        if self.norm_pix_loss:
            mean = x.mean(dim=-1, keepdim=True)
            var = x.var(dim=-1, keepdim=True)
            x = (x - mean) / (var + 1.0e-6) ** 0.5

        if mask is not None and self.use_mask_loss:
            return F.mse_loss(x_hat, x.view(x_hat.shape), reduction="none") * mask

        return F.mse_loss(x_hat, x.view(x_hat.shape), reduction="none")

    def accuracy_forward(self, preds, labels):
        classifier_accs = []
        for i, classifier in enumerate(self.classifiers):
            label_idx = classifier["label_index"]
            acc = self.classification_heads[i].accuracy_forward(
                preds[i], labels[label_idx]
            )
            classifier_accs.append(acc)
        return classifier_accs

    def loss_forward(self, x, x_hat, labels, preds, mask=None):
        loss_recon = self.loss_recon_forward(x, x_hat, mask)
        loss = loss_recon.mean()

        classifier_losses = []
        for i, classifier in enumerate(self.classifiers):
            label_idx = classifier["label_index"]
            class_loss = self.classification_heads[i].loss_forward(
                preds[i], labels[label_idx]
            )
            loss += self.classifiers[i]["loss_weight"] * class_loss
            classifier_losses.append(class_loss)

        return loss, [loss_recon] + classifier_losses

    def augment_forward(self, x, y, feature: bool):
        if self.augment_probability == 0:
            return x, y

        if (
            self.feature_extractor_config["augmentation"]["time"]["use"]
            or self.feature_extractor_config["augmentation"]["frequency"]["use"]
        ):
            random_choice = torch.rand(x.shape[0]) < self.augment_probability

            if not feature:
                x[random_choice] = self.audio_augment(x[random_choice])
            elif feature:
                x[random_choice] = self.feature_augment(x[random_choice])

            if self.feature_extractor_config["augmentation"]["label_index"] is not None:
                y[
                    random_choice,
                    self.feature_extractor_config["augmentation"]["label_index"],
                ] = 1

        return x, y

    def on_fit_start(self):
        super().on_fit_start()
        self.model_before_fit = copy.deepcopy(self.state_dict())

    def on_fit_end(self):
        super().on_fit_end()
        self.model_after_fit = copy.deepcopy(self.state_dict())

        self.mode_update = {}
        for key in self.model_before_fit.keys():
            self.mode_update[key] = (
                self.model_after_fit[key].cpu() - self.model_before_fit[key].cpu()
            )

        self.overall_epoch = (self.fl_round * self.epochs) + self.current_epoch

    def on_train_epoch_start(self):
        super().on_train_epoch_start()

    def log_loss(
        self,
        loss,
        loss_separate,
        acc_separate=None,
        log_type="train",
        recon_idx=None,
        dataloader_idx=None,
        suffix="",
        prefix="",
    ):
        if dataloader_idx is None or dataloader_idx == 0:
            self.log(
                prefix + "fl/fl_round" + suffix,
                self.fl_round,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                batch_size=self.batch_size,
                sync_dist=True,
                add_dataloader_idx=False,
            )

            self.log(
                prefix + "fl/overall_epoch" + suffix,
                self.overall_epoch,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                batch_size=self.batch_size,
                sync_dist=True,
                add_dataloader_idx=False,
            )

        self.log(
            prefix + f"{log_type}/loss" + suffix,
            loss,
            on_step=True if log_type == "train" else False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            batch_size=self.batch_size,
            sync_dist=True,
            add_dataloader_idx=True if log_type == "test" else False,
        )

        if recon_idx is not None:
            self.log(
                prefix + f"{log_type}/loss_recon" + suffix,
                loss_separate[recon_idx].mean(),
                on_step=False,
                on_epoch=True,
                prog_bar=False if log_type == "train" else True,
                logger=True,
                batch_size=self.batch_size,
                sync_dist=True,
            )
            head_idx = recon_idx + 1
        else:
            head_idx = 0

        for i, loss_sep in enumerate(loss_separate[head_idx:]):
            self.log(
                prefix
                + f"{log_type}/loss_{self.classifiers[i]['label_name']}"
                + suffix,
                loss_sep.mean(),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                batch_size=self.batch_size,
                sync_dist=True,
            )
            if acc_separate is not None:
                self.log(
                    prefix
                    + f"{log_type}/acc_{self.classifiers[i]['label_name']}"
                    + suffix,
                    acc_separate[i],
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False if log_type == "train" else True,
                    logger=True,
                    batch_size=self.batch_size,
                    sync_dist=True,
                )

    def training_step(self, batch, batch_idx):
        x, y = batch

        x, y = self.augment_forward(x, y, self.use_preprocessing)

        x_vec, y_vec = self.feature_forward(x, y, shuffle=True)

        if not self.use_preprocessing:
            x_vec, y_vec = self.augment_forward(x_vec, y_vec, feature=True)

        x_vec, z, mask, preds = self.forward(x_vec, y_vec)
        x_hat = preds[0]

        loss, loss_separate = self.loss_forward(x_vec, x_hat, y_vec, preds[1:], mask)
        loss = loss.mean()

        if self.ditto_manual:
            opt = self.optimizers()
            opt.zero_grad()
            self.manual_backward(loss)
            # self.clip_gradients(opt, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
            self.local_ditto(manual_step=False)
            opt.step()
        else:
            loss += self.local_ditto_loss()

        self.log_loss(
            loss,
            loss_separate,
            acc_separate=None,
            log_type="train",
            recon_idx=0,
        )

        return loss

    def on_train_epoch_end(self):
        super().on_train_epoch_end()

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()

    def on_validation_start(self):
        super().on_validation_start()
        self.validation_losses = torch.tensor([])

    def validation_step(self, batch, batch_idx):
        x, y = batch

        x, y = self.augment_forward(x, y, self.use_preprocessing)

        x_vec, y_vec = self.feature_forward(x, y, shuffle=True)

        if not self.use_preprocessing:
            x_vec, y_vec = self.augment_forward(x_vec, y_vec, feature=True)

        x_vec, z, mask, preds = self.forward(x_vec, y_vec)
        x_hat = preds[0]

        loss, loss_separate = self.loss_forward(x_vec, x_hat, y_vec, preds[1:], mask)
        loss = loss.mean()

        acc_separate = self.accuracy_forward(preds[1:], y_vec)

        self.log_loss(
            loss,
            loss_separate,
            acc_separate=acc_separate,
            log_type="val",
            recon_idx=0,
        )

        self.validation_losses = torch.cat(
            [
                self.validation_losses,
                loss_separate[0]
                .mean(axis=tuple(np.arange(loss_separate[0].ndim)[1:]))
                .cpu()
                .detach(),
            ]
        )

        return loss

    def on_validation_end(self):
        super().on_validation_end()

    def on_test_epoch_start(self) -> None:
        super().on_test_epoch_start()

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        if dataloader_idx != self.dataloader_idx:
            self.dataloader_idx = dataloader_idx

        x, y = batch

        x_vec, y_vec = self.feature_forward(x, y, shuffle=True)

        x_vec, z, mask, preds = self.forward(x_vec, y_vec)
        x_hat = preds[0]

        loss, loss_separate = self.loss_forward(x_vec, x_hat, y_vec, preds[1:], mask)
        loss = loss.mean()

        acc_separate = self.accuracy_forward(preds[1:], y_vec)

        # Save for anomaly detection
        first_dim = 1 if y[0].ndim == 1 else x.size(0)

        latent_feature = z.view(first_dim, -1, *list(z.shape[1:])).cpu().numpy()
        if self.reduce_test_samples:
            recon_diff = (
                self.loss_recon_forward(x_vec, x_hat)
                .view(first_dim, -1)
                .mean(dim=1)
                .cpu()
                .numpy()
            )
        else:
            recon_diff = (
                self.loss_recon_forward(x_vec, x_hat)
                .view(first_dim, -1, *list(x_vec.shape[1:]))
                .cpu()
                .numpy()
            )

        if self.use_test_memmap:
            if self.recon_diffs is None:
                self.recon_diffs = self.init_memmap_storage(recon_diff.shape[1:])
                self.latent_features = self.init_memmap_storage(
                    latent_feature.shape[1:]
                )
            else:
                self.recon_diffs.resize(
                    (self.recon_diffs.shape[0] + first_dim, *list(recon_diff.shape[1:]))
                )
                self.latent_features.resize(
                    (
                        self.latent_features.shape[0] + first_dim,
                        *list(latent_feature.shape[1:]),
                    )
                )

            self.recon_diffs[-first_dim:] = recon_diff
            self.latent_features[-first_dim:] = latent_feature
            self.recon_diffs.flush()
            self.latent_features.flush()

        else:
            self.latent_features.extend(latent_feature)
            self.recon_diffs.extend(recon_diff)

        for idx, key in enumerate(self.latent_labels.keys()):
            if y_vec[idx].ndim == 2:
                y_vec[idx] = y_vec[idx].argmax(dim=1)

            if not y_vec[idx].view(first_dim, -1).unique(dim=1).size(1) == 1:
                logger.warning(
                    f"Label {key} has more than one unique value for feature"
                )

            if self.reduce_test_samples:
                if y_vec[idx].view(first_dim, -1).unique(dim=1).size(1) == 1:
                    latent_label = (
                        y_vec[idx].view(first_dim, -1).max(axis=1)[0].cpu().numpy()
                    )
                else:
                    latent_label = (
                        y_vec[idx].view(first_dim, -1).mean(dim=1).cpu().numpy()
                    )
            else:
                latent_label = y_vec[idx].view(first_dim, -1).cpu().numpy()

            if self.latent_labels[key].size == 0:
                self.latent_labels[key] = latent_label
            else:
                self.latent_labels[key] = np.append(
                    self.latent_labels[key], latent_label, axis=0
                )

        self.log_loss(
            loss,
            loss_separate,
            acc_separate=acc_separate,
            log_type="test",
            dataloader_idx=dataloader_idx,
            recon_idx=0,
        )

        if self.plot_reconstruction and self.logger is not None:
            if self.trainer.num_test_batches[dataloader_idx] == batch_idx + 1:
                if x_vec.ndim == 2:
                    x_vec = x_vec.view(x.size(0), -1, *list(x_vec.shape[1:]))
                    x_hat = x_hat.view(x.size(0), -1, *list(x_hat.shape[1:]))

                plot_tb_reconstruction(
                    x_vec,
                    x_hat,
                    self.logger.experiment,
                    (self.fl_round * self.epochs) + self.current_epoch,
                    category="Reconstruction",
                )

                plot_tb_reconstruction(
                    x_vec - x_hat,
                    x_hat - x_vec,
                    self.logger.experiment,
                    (self.fl_round * self.epochs) + self.current_epoch,
                    category="Difference",
                )

        return loss

    def on_test_epoch_end(self):
        self.dataloader_idx = 0
        for algorithm in self.addon_algorithms:
            algorithm.run(
                features_fit=self.latent_features,
                features_test=self.latent_features,
                labels_fit=self.latent_labels,
                labels_test=self.latent_labels,
                log_func=self.log,
                logger=self.logger,
                epoch=self.current_epoch,
                description="latent",
            )

            algorithm.run(
                features_fit=self.recon_diffs,
                features_test=self.recon_diffs,
                labels_fit=self.latent_labels,
                labels_test=self.latent_labels,
                log_func=self.log,
                logger=self.logger,
                epoch=(self.fl_round * self.epochs) + self.current_epoch,
                description="recon_diff",
                fast_needed=True,
                verbose_logging=True,
            )

        if isinstance(self.latent_features, list):
            self.latent_features.clear()
            self.recon_diffs.clear()
        elif isinstance(self.latent_features, np.memmap):
            self.latent_features.flush()
            self.recon_diffs.flush()
            os.remove(self.latent_features.filename)
            os.remove(self.recon_diffs.filename)
            self.latent_features = None
            self.recon_diffs = None

        for key in self.latent_labels.keys():
            self.latent_labels[key] = np.array([])

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch

        x_vec, y_vec = self.feature_forward(x, y, shuffle=False)
        x_vec, z, preds = self.forward(x_vec, y_vec)

        first_dim = 1 if y[0].ndim == 1 else x.size(0)

        new_shape = first_dim, -1, *list(x_vec.shape[1:])
        x_vec = x_vec.reshape(new_shape)
        z = z.view(first_dim, -1, z.size(-1)).cpu()  # .numpy()
        preds[0] = preds[0].view(new_shape).cpu()
        preds[1:] = [
            pred.view(first_dim, -1, pred.size(-1)).cpu() for pred in preds[1:]
        ]
        y_vec = [y.view(first_dim, -1).cpu() for y in y_vec]

        return (x_vec, z, None, preds), y_vec

    def configure_optimizers(self):
        raise NotImplementedError

    def run_algorithms(
        self,
        features_fit,
        features_test,
        labels_fit,
        labels_test,
        description,
        file_names=None,
    ):
        results = []
        self.dataloader_idx = 0
        for algorithm in self.addon_algorithms:
            logger.info(
                f"Running algorithm {algorithm.__class__.__name__} on {description}"
            )
            results.append(
                algorithm.run(
                    features_fit=features_fit,
                    features_test=features_test,
                    labels_fit=labels_fit,
                    labels_test=labels_test,
                    log_func=self.log,
                    logger=self.logger,
                    epoch=self.current_epoch,
                    description=description,
                    file_names=file_names,
                    model=self,
                )
            )
        return results

    def get_model_size(self):
        """
        Returns the size of the model in bytes for all or only the trainable parameters.
        """
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def get_model_size_mb(self):
        """
        Returns the size of the model in megabytes.
        """
        return self.get_model_size() / (1024 * 1024)
