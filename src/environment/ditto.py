# https://github.com/litian96/ditto/blob/master/flearn/trainers_MTL/ditto.py#L118

import logging

import lightning as L
import torch
from tensordict import TensorDict
from tqdm.auto import tqdm

from federated_learning.client import Client
from federated_learning.device import Device
from federated_learning.server import Server

from .base_fl_env import BaseFederatedEnv

logger = logging.getLogger("environment." + __name__)
logger.setLevel(logging.INFO)


class DittoEnv(BaseFederatedEnv):
    def __init__(
        self,
        ditto_manual: bool = False,
        ditto_lambda: float | None = None,
        single_ditto_round: bool = False,
        server_softmax: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.observation_action_key = kwargs.get(
            "observation_action_key", "batches"
        )  # losses batches
        self.ditto_manual = ditto_manual  # Whether to use manual optimization for Ditto
        self.ditto_lambda = ditto_lambda  # Weight for the server update
        self.single_ditto_round = (
            single_ditto_round  # If True, only one round of Ditto per step
        )
        self.server_softmax = server_softmax

        # reverse order of self.devices so client is first
        self.devices = {
            "client": self.clients,
            "server": self.servers,
        }

        self.global_model = self.servers[0].get_model(
            remove_keys=[
                "num_batches_tracked",
                # "running_mean",
                # "running_var",
                "feature_extractor",
            ]
        )  # Initialize global model from the server

        for client in self.clients:
            client.model.automatic_optimization = not self.ditto_manual
            client.model.ditto_manual = self.ditto_manual
            client.model.global_model = self.global_model
            client.model.ditto_lambda = self.ditto_lambda

        if self.ditto_lambda is None:
            logger.warning(
                "Ditto lambda is not set. Using TD3 for determining the lambda value."
            )
        else:
            logger.warning(
                f"Ditto lambda is set to {self.ditto_lambda}. Using it for all clients updates and FedAvg for server."
            )

    def _server_agg(self, device: Server, action: torch.Tensor, gradient: bool = False):
        if self.ditto_lambda is None:
            if self.server_softmax:
                action = torch.functional.F.softmax(action, dim=0)
            else:
                action = action / action.sum()
        else:
            # Weighted average of the gradients from the clients
            action_range = self.observation_mapper["server"][
                self.observation_action_key
            ]
            action = self.state["server"]["observation"][0][
                action_range[0] : action_range[1]
            ]
            action = torch.functional.F.softmax(action, dim=0)

        if gradient:
            device.aggregate(
                target=device.W,
                sources=[client.dW_value() for client in self.clients],
                source_weights=action,
                is_gradient_update=True,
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
                remove_keys=[
                    "num_batches_tracked",
                    # "running_mean",
                    # "running_var",
                    "feature_extractor",
                ],
            )

    def _client_agg(
        self,
        device: Client,
        action: torch.Tensor,
        global_model: dict[str, torch.Tensor],
    ):
        device.load_model(device.local_model)
        device.model.global_model = self.global_model

        if self.ditto_lambda is None:
            device.model.ditto_lambda = action[0].item()
        else:
            device.model.ditto_lambda = self.ditto_lambda

        # This is performed per batch
        # eff_grad = grads[1][layer] + self.lam * (self.local_models[idx][layer] - self.global_model[layer])
        # self.local_models[idx][layer] = self.local_models[idx][layer] - self.learning_rate * eff_grad

    def _device_aggregate(self, device: Device, action: TensorDict):
        if isinstance(device, Server):
            device.sync_W_to_active()
            self.global_update_old = device.save_old_model()
            self._server_agg(device, action)
            self.global_model = device.sync_W_to_active()
            self.global_update = device.get_model_update()

        elif isinstance(device, Client):
            action = action.to(device.model.device)
            self._client_agg(device, action, self.global_model)

    def _step(self, tensordict: TensorDict) -> TensorDict:
        step_td = TensorDict()

        self.layer_keys = (
            [k for k, p in self.servers[0].model.named_parameters() if p.requires_grad]
            if self.layer_keys is None
            else self.layer_keys
        )

        for group_name, group in self.devices.items():
            actions = (
                tensordict[group_name]["action"]
                if group_name in self.group_map
                else torch.ones(len(group))
            )
            rewards = []
            failed = False

            # Collect state before (model, loss)
            for dev_idx, device in tqdm(
                enumerate(group), desc=f"Training {group_name}", total=len(group)
            ):
                action = actions[dev_idx]

                # check if any action is nan
                if action.isnan().any():
                    logger.warning(f"Action is NaN for {group_name} {dev_idx}")
                    print(tensordict[group_name]["observation"])

                # Aggregate the Server
                if isinstance(device, Server):
                    result_before_agg = device.validate(log=False)

                    self._device_aggregate(device, action)

                    result_after_agg = result_after_train = device.validate(
                        step=self.clients[0].trainer.global_step,
                        epoch=self.clients[0].trainer.current_epoch,
                    )
                    failed, result_after_agg = self._check_nan(
                        device, group_name, dev_idx, result_after_agg
                    )

                # Train the client model and aggregate
                if isinstance(device, Client):
                    # Local model
                    self._device_aggregate(device, action)

                    result_before_agg = device.validate()

                    result_after_train = result_after_agg = device.fit(fl_mode=True)

                    failed, result_after_agg = self._check_nan(
                        device, group_name, dev_idx, result_after_agg
                    )

                    device.local_model = device.get_model(
                        remove_keys=[
                            "num_batches_tracked",
                            # "running_mean",
                            # "running_var",
                            "feature_extractor",
                        ]
                    )

                    if not self.single_ditto_round:
                        # Global model
                        device.load_model(self.global_model)
                        device.model.global_model = None

                        device.fit(fl_mode=True)

                        device.global_model = device.get_model(
                            remove_keys=[
                                "num_batches_tracked",
                                # "running_mean",
                                # "running_var",
                                "feature_extractor",
                            ]
                        )

                reward = self._get_reward(
                    result_before_agg,
                    result_after_agg,
                    result_after_train,
                    failed=failed,
                )

                if reward.isnan():
                    print(
                        f"!!! NaN reward for {group_name} {dev_idx}. Resetting model to old one."
                    )

                rewards.append(reward)
                device.model.fl_round += 1

            if group_name in self.group_map:
                step_td[group_name] = TensorDict(
                    {"reward": torch.tensor(rewards)},
                    batch_size=len(self.group_map[group_name]),
                )

            logger.info(
                f"Step {self.current_step} - {group_name} rewards: {['%.2f' % r for r in rewards]}"
            )

        for client in self.clients:
            client.load_model(client.local_model)

        # Get new state
        self.state = self._get_state()

        step_td.update(self.state)

        # Check if done
        self.current_step += 1
        done = self.current_step >= self.max_steps
        if done:
            logger.info(f"Step {self.current_step} - Done")

        step_td.update(self.get_done_td(done))

        return step_td
