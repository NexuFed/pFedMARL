import logging

import lightning as L
import torch
from tensordict import TensorDict

from components.client import Client
from components.device import Device
from components.server import Server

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
        # device.W = device.add_model_update(
        #     global_update, target=device.W, weight=action
        # )
        # device.W = device.add_model_update(
        #     device.dW, target=device.W, weight=(1 - action)
        # )

        # action = 0.5 * (action + 1.0)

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

    # def _step(self, tensordict: TensorDict) -> TensorDict:
    #     # if self.current_validation == 0:
    #     #     for group_name in self.group_map.keys():
    #     #         for dev_idx, reward in enumerate(self.devices[group_name]):
    #     #             if self.device_rewards and group_name in self.device_rewards:
    #     #                 self.devices[group_name][dev_idx].load_model(
    #     #                     self.device_rewards[group_name][dev_idx][1]
    #     #                 )
    #     #     self.device_rewards = {
    #     #         group_name: {} for group_name in self.group_map.keys()
    #     #     }

    #     step_td = super()._step(tensordict)

    #     # for group_name in self.group_map.keys():
    #     #     group_reward = step_td[group_name]["reward"]
    #     #     for dev_idx, reward in enumerate(group_reward):
    #     #         if (
    #     #             dev_idx in self.device_rewards[group_name]
    #     #             and self.device_rewards[group_name][dev_idx][0] > reward
    #     #         ):
    #     #             continue

    #     #         self.device_rewards[group_name][dev_idx] = (
    #     #             reward,
    #     #             self.devices[group_name][dev_idx].W,
    #     #         )

    #     step_td = TensorDict()

    #     for group_name, group in self.devices.items():
    #         rewards = []
    #         for dev_idx, device in enumerate(group):
    #             if group_name == "client":
    #                 reward = tensordict[group_name]["action"][dev_idx]
    #                 if "adversarial" in device.tags:
    #                     reward = 1 - reward
    #                 rewards.append(reward)
    #             elif group_name == "server":
    #                 reward = []
    #                 for client_idx, action in enumerate(
    #                     tensordict[group_name]["action"][dev_idx]
    #                 ):
    #                     reward.append(
    #                         -1 * action
    #                         if "adversarial" in self.devices["client"][client_idx].tags
    #                         else action
    #                     )
    #                 rewards.append(torch.tensor(reward).mean())

    #         step_td[group_name] = TensorDict(
    #             {"reward": torch.tensor(rewards)},
    #             batch_size=len(self.group_map[group_name]),
    #         )

    #     step_td = self._new_state(step_td)

    #     return step_td
