import logging
import math

import torch
import torch.nn as nn

from models.ast.layers.feature_augment import AugmentMelSTFT, AugmentMelWave
from models.ast.layers.heads import ReconstructionHead
from models.ast.mae import MAE
from models.base.feature.identity_feature import Identity
from models.base.feature.lmbe_feature import LMBE
from models.base_model import BaseModel

logger = logging.getLogger("model." + __name__)


class ASTModel(BaseModel):
    def __init__(
        self,
        min_lr: float = 1e-6,
        weight_decay: float = 0.05,
        warmup_epochs: int = 40,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.save_hyperparameters()

        self.c = self.input_dim[-3]
        self.h = self.input_dim[-2]
        self.w = self.input_dim[-1]

        self.min_lr = min_lr
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs

        self.model = MAE(c=self.c, h=self.h, w=self.w, **self.module_params)

        self.init_classification_heads(self.model.latent_dim)

        self.init_model_attributes()
        self.init_augmentation()

        self.reconstruction_head = ReconstructionHead(
            self.decoder_embed_dim, self.patch_size, self.grid_size, self.c
        )

    @classmethod
    def get_feature_extractor(cls, feature_extractor_config: dict | None) -> nn.Module:
        if feature_extractor_config is None:
            return Identity()
        else:
            return LMBE(**feature_extractor_config)

    def init_augmentation(self):
        # Audio Augmentation
        if self.feature_extractor_config["augmentation"]["time"]["use"]:
            self.audio_augment = AugmentMelWave()
        else:
            self.audio_augment = nn.Identity()

        # Spectrogram + Masking
        if self.feature_extractor_config["augmentation"]["frequency"]["use"]:
            self.feature_augment = AugmentMelSTFT(freqm=40, timem=50)
        else:
            self.feature_augment = nn.Identity()

        self.augment_probability = self.feature_extractor_config["augmentation"][
            "percentage"
        ]

    def init_model_attributes(self):
        self.patch_size = self.model.patch_size
        self.encoder_embed_dim = self.model.encoder_embed_dim
        self.decoder_embed_dim = self.model.decoder_embed_dim
        self.grid_size = self.model.grid_size

    def forward(self, x, y=None):
        x, encode_embedding, mask_index, decode_embeeding = self.model(x)

        pred_x = self.reconstruction_head(decode_embeeding)

        predictions = []
        for classifier in self.classification_heads:
            predictions.append(classifier(encode_embedding.mean(dim=1)))

        mask = self.model.get_image_mask(mask_index).to(x)

        return x, encode_embedding, mask, [pred_x] + predictions

    def lambda_scheduler(self, epoch):
        # Linear Warmup + Cosine Scheduler

        epoch = self.overall_epoch if self.overall_epoch > epoch else epoch

        return (
            epoch / self.warmup_epochs
            if epoch < self.warmup_epochs
            else 0.5
            * (
                1
                + math.cos(
                    (epoch - self.warmup_epochs)
                    / (self.total_epochs - self.warmup_epochs)
                    * math.pi
                )
            )
            + self.min_lr
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            betas=(0.9, 0.95),
            weight_decay=self.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=self.lambda_scheduler
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "epoch"}]
