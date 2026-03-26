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
        super(AEClassificationHead, self).__init__(flattened_size, *args, **kwargs)
        self.latent_dim = flattened_size
        self.hidden_dim = hidden_dim

        # Define the fully connected layer for classification
        # self.classifier = nn.Linear(embedding_dim, num_classes)
        self.classifier = nn.Sequential(
            # nn.MaxPool1d(kernel_size=kernel_size, stride=kernel_size),
            nn.Linear(self.latent_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features=self.num_classes),
        )

        self.apply(self._init_weights)
