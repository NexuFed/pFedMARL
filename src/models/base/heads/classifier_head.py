import torch
import torchmetrics
import torchmetrics.classification


class ConvertToIntAndNLLLoss(torch.nn.Module):
    def __init__(self, weight=None):
        super(ConvertToIntAndNLLLoss, self).__init__()
        self.loss_fn = torch.nn.NLLLoss(weight=weight, ignore_index=-1)

    def forward(self, input, target):
        target = target.to(torch.int64)
        return self.loss_fn(input, target)


class BaseClassificationHead(torch.nn.Module):
    def __init__(
        self,
        flattened_size,
        num_classes,
        dropout=0.0,
        multi_label=False,
        class_weights=None,
        use_activation=True,
        **kwargs,
    ):
        super(BaseClassificationHead, self).__init__()
        self.flattened_size = flattened_size
        self.num_classes = num_classes
        self.dropout = dropout
        self.use_activation = use_activation

        # Define the model head for classification
        self.classifier = torch.nn.Sequential()

        if multi_label:
            if self.use_activation:
                self.output = torch.nn.Sigmoid()
                self.loss = torch.nn.BCELoss(weight=class_weights)
            else:
                self.output = torch.nn.Identity()
                self.loss = torch.nn.BCEWithLogitsLoss(weight=class_weights)

            self.accuracy = torchmetrics.classification.MultilabelF1Score(
                num_labels=num_classes, threshold=0.5, average="macro"
            )
        else:
            if self.use_activation:
                self.output = torch.nn.LogSoftmax(dim=1)
                self.loss = ConvertToIntAndNLLLoss(weight=class_weights)
            else:
                self.output = torch.nn.Identity()
                self.loss = torch.nn.CrossEntropyLoss(
                    weight=class_weights, ignore_index=-1
                )

            self.accuracy = torchmetrics.classification.MulticlassF1Score(
                num_classes=num_classes
            )

        # self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, torch.nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, torch.nn.Linear) and m.bias is not None:
                torch.nn.init.constant_(m.bias, 0.0)

        elif isinstance(m, torch.nn.Conv2d):
            # NOTE conv was left to pytorch default in my original init
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0.0)

        elif isinstance(
            m, (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm2d)
        ):
            torch.nn.init.constant_(m.bias, 0.0)
            torch.nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # Assuming x has shape [B, E]

        # Pass through the fully connected layer
        y = self.classifier(x)  # Resulting shape will be [B, num_classes]
        y = self.output(y)

        return y

    def loss_forward(self, pred, y):
        return self.loss(pred, y.to(dtype=torch.int))

    def accuracy_forward(self, pred, y):
        return self.accuracy(pred, y)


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
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(self.latent_dim, out_features=hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, out_features=self.num_classes),
        )
        self.apply(self._init_weights)
