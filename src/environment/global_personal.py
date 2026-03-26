import logging

import lightning as L
import torch
from tensordict import TensorDict

from federated_learning.client import Client
from federated_learning.device import Device
from federated_learning.server import Server

from .base_fl_env import BaseFederatedEnv

# Set the logging level to ERROR to suppress lower-level logs
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
L.__version__

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class GlobalLocalFederatedEnv(BaseFederatedEnv):
    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.device_rewards = None

    def _reset(self, tensordict: TensorDict | None = None, **kwargs) -> TensorDict:
        # Reset the server and clients.
        return super()._reset(tensordict, **kwargs)

    def _server_agg(self, device: Server, action):
        if self.use_gradients:
            device.aggregate(
                target=device.W,
                sources=[client.dW_value() for client in self.clients],
                source_weights=action,
                is_gradient_update=True,
                normalize_weights=True,
                remove_keys=[
                    "num_batches_tracked",
                    # "running_mean",
                    # "running_var",
                    "feature_extractor",
                ],
            )
        else:
            device.aggregate(
                target=device.W,
                sources=[client.W_value() for client in self.clients],
                source_weights=action,
                is_gradient_update=False,
                normalize_weights=True,
                remove_keys=[
                    "num_batches_tracked",
                    # "running_mean",
                    # "running_var",
                    "feature_extractor",
                ],
            )

    def _client_agg(self, device: Client, action, global_update):
        if self.use_gradients:
            device.aggregate(
                target=device.W,
                sources=[self.global_update, device.dW],
                source_weights=torch.cat([action, (1 - action)]),
                is_gradient_update=True,
                remove_keys=[
                    "num_batches_tracked",
                    "running_mean",
                    "running_var",
                    "feature_extractor",
                ],
            )
        else:
            device.aggregate(
                target=device.W,
                sources=[self.global_model, device.W],
                source_weights=torch.cat([action, (1 - action)]),
                is_gradient_update=False,
                remove_keys=[
                    "num_batches_tracked",
                    "running_mean",
                    "running_var",
                    "feature_extractor",
                ],
            )

    def _device_aggregate(self, device: Device, action: TensorDict):
        if isinstance(device, Server):
            device.sync_W_to_active()
            if self.current_validation == 0:
                device.save_old_model()
            else:
                device.load_old_model()
            self._server_agg(device, action)
            self.global_model = device.sync_W_to_active()
            self.global_update = device.get_model_update()

        elif isinstance(device, Client):
            action = action.to(device.model.device)
            if self.current_validation == 0 and not self.use_gradients:
                device.save_old_model()
            else:
                device.load_old_model()
            self._client_agg(device, action, self.global_update)
            device.sync_W_to_active()  # This might also cause problems

    def _check_nan(
        self,
        device: Device,
        group_name: str,
        dev_idx: int,
        result_after_agg: list[dict],
    ):
        failed = False
        if torch.tensor(result_after_agg[0]["val/loss"]).isnan():
            logger.warning(f"Loss is NaN for {group_name} {dev_idx}")

            print(
                f"!!! NaN loss for {group_name} {dev_idx}. Resetting model to old one."
            )

            device.load_old_model()
            action = torch.tensor(1.0)
            device.W = device.add_model_update(
                device.dW, target=device.W, weight=action
            )
            device.sync_W_to_active()

            result_after_agg = device.validate()
            failed = True

        return failed, result_after_agg
