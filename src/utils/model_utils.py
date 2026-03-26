# def get_class_from_str(class_name: str):
#     return globals()[class_name]

import torch


def init_weights(m: torch.nn.Module):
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
        m,
        (
            torch.nn.LayerNorm,
            torch.nn.GroupNorm,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm1d,
        ),
    ):
        torch.nn.init.constant_(m.bias, 0.0)
        torch.nn.init.constant_(m.weight, 1.0)
