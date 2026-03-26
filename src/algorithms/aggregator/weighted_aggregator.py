import torch

from algorithms.aggregator.base_aggregator import BaseAggregator
from components.device import Device


class WeightedAggregator(BaseAggregator):
    def __init__(self):
        pass

    def aggregate(
        self, clients: list[Device], source_weights: torch.Tensor
    ) -> tuple[list[dict], dict]:
        # Get state_dicts and aggregate
        server_model = {}

        for client, source_weight in zip(clients, source_weights):
            for name, param in client.model.named_parameters():
                if param.requires_grad:
                    if name not in server_model:
                        server_model[name] = torch.zeros_like(param)

                    server_model[name] += source_weight * param

        return server_model
