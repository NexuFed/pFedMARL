import torch
import torchmetrics
import torchmetrics.classification


class ConvertToIntAndNLLLoss(torch.nn.Module):
    def __init__(self, weight=None):
        super().__init__()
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
        super().__init__()
        self.flattened_size = flattened_size
        self.num_classes = num_classes
        self.dropout = dropout
        self.use_activation = use_activation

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

    def _init_weights(self, module):
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, torch.nn.Conv2d):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0.0)
        elif isinstance(
            module, (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm2d)
        ):
            torch.nn.init.constant_(module.bias, 0.0)
            torch.nn.init.constant_(module.weight, 1.0)

    def forward(self, x):
        y = self.classifier(x)
        return self.output(y)

    def loss_forward(self, pred, y):
        return self.loss(pred, y.to(dtype=torch.int))

    def accuracy_forward(self, pred, y):
        return self.accuracy(pred, y)
