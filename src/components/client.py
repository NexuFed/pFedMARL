# Federated Learning Client
import copy
import logging
from pathlib import Path

import lightning as L
import torch

from components.device import Device
from config.fl_model import AdversaryType
from models.base.feature.identity_feature import AdditiveNoise


class Client(Device):
    def __init__(
        self,
        client_id: str | int,
        data_module: L.LightningDataModule,
        epoch: int | None = None,
        extra_callbacks: list | None = None,
        label_names: list[str] | None = None,
        reset_trainer_on_fit: bool = True,
        **kwargs,
    ):
        super().__init__(client_id=client_id, **kwargs)
        self.epoch = epoch
        self.adversary_type = None

        if hasattr(data_module.datasets[0], "data"):
            data_module.prepared = True

        self.init_trainable(
            extra_callbacks=extra_callbacks,
            data_module=data_module,
            label_names=label_names,
        )
        self.reset_trainer_on_fit = reset_trainer_on_fit

        self.data_module.setup("fit")
        self.data_module.setup("test")

    def adversarial(
        self,
        adversary_strength: float = 1.0,
        adversary_type: AdversaryType = AdversaryType.WEIGHT_UPDATE,
    ):
        self.adversary_strength = adversary_strength
        self.adversary_type = adversary_type
        self.tags["adversarial"] = adversary_type.name

        if self.adversary_type == AdversaryType.FEATURE_NOISE:
            self.model.feature_post_processor = AdditiveNoise(
                noise_level=adversary_strength
            )

    def apply_param_noise(self, params: dict[str, torch.Tensor]):
        if self.adversary_type == AdversaryType.WEIGHT_UPDATE:
            # Add noise to param dict
            for param in params.values():
                if isinstance(param, torch.Tensor):
                    param.data += torch.randn_like(param) * self.adversary_strength

    def W_value(self):
        W = copy.deepcopy(self.W)
        self.apply_param_noise(W)
        return W

    def dW_value(self):
        dW = copy.deepcopy(self.dW)
        self.apply_param_noise(dW)
        return dW
