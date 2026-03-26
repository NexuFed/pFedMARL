import torch.nn as nn

from models.base.heads.classifier_head import BaseClassificationHead


class AEClassificationHead(BaseClassificationHead):
    def __init__(
        self,
        flattened_size,
        *args,
        hidden_dim=128,
        **kwargs,
    ):
        super().__init__(flattened_size, *args, **kwargs)
        self.latent_dim = flattened_size
        self.hidden_dim = hidden_dim

        self.classifier = nn.Sequential(
            nn.Linear(self.latent_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features=self.num_classes),
        )

        self.apply(self._init_weights)
