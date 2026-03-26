from pathlib import Path

from pydantic import BaseModel

from config.logger_model import LOG_FOLDER, LoggerModel
from config.trainer_model import CallbackModel, TrainerModel


class EnvironmentModel(BaseModel):
    enable_checks: bool = False
    max_servers: int = 1
    max_clients: int | None = None
    batch_size: int | None = None
    device: str = "cpu"
    max_global_steps: int | None = 0
    norm_obs_reward: bool = False
    ditto_manual: bool = True
    ditto_lambda: float | None = None
    single_ditto_round: bool = False
    train_after_agg: bool = False  # Whether to train clients after aggregation
    validations_per_round: int = 0
    test_period: int = 2  # Number of rounds between tests


class AgentModel(BaseModel):
    # Policy Network
    share_parameters_policy: bool = False
    centralized_policy: bool = False
    depth_policy: int = 2
    num_cells_policy: int | list[int] = 256
    activation_class_policy: str = "torch.nn.ReLU"  # torch.nn.Tanh,
    last_activation_policy: str = "torch.nn.Identity"
    annealing_num_steps: int = 90
    noise_type: str = "AdditiveGaussian"
    init_value: float = 0.25
    end_value: float = 0.1
    mean: float = 0.0
    std: float = 0.01
    # Value Network
    share_parameters_critic: bool = True
    centralized_critic: bool = True
    depth_critic: int = 2
    num_cells_critic: int | list[int] = 256
    activation_class_critic: str = "torch.nn.Tanh"
    dropout_policy: float = 0.1
    dropout_critic: float = 0.1


class TD3LossModel(BaseModel):
    gamma: float = 0.82
    lmbda: float | None = 0.67
    polyak_tau: float = 0.99
    actor_lr: float = 1e-3
    critic_lr: float = 1e-4
    actor_weight_decay: float = 0.0
    critic_weight_decay: float = 0.0

    num_qvalue_nets: int = 2
    loss_function: str = "smooth_l1"


class CollectorModel(BaseModel):
    total_frames: int = -1
    frames_per_batch: int = 1  # 2 causes gradient stacking bug
    max_frames_per_traj: int | None = (
        None  # Reset the environment after this many frames
    )
    init_random_frames: int = 0
    device: str | None = "cpu"
    storing_device: str | None = "cpu"
    env_device: str | None = "cpu"
    policy_device: str | None = "cpu"


class BufferModel(BaseModel):
    device: str | None = "cpu"
    train_batch_size: int = 8
    memory_size: int = 100000
    prb: bool = True
    alpha: float = 0.7
    beta: float = 0.5
    prefetch: int = 0


class TD3Model(BaseModel):
    batch_size: int = 8
    train_freq: float = 1
    collections_per_call: int = 1
    initial_collect_steps: int = 1
    max_grad_norm: float = 10.0
    test_freq: int = 200
    policy_update_delay: int = 3
    perform_validation: bool = False
    perform_test: bool = True
    hp_metric_name: str = "val/loss"
    agent_config: AgentModel = AgentModel()
    loss_config: TD3LossModel = TD3LossModel()
    collector_config: CollectorModel = CollectorModel()
    buffer_config: BufferModel = BufferModel()


class ReinforcementLearningModel(BaseModel):
    environment_name: str = "pfedmarl"
    environment_config: EnvironmentModel = EnvironmentModel()
    algorithm_name: str = "td3"
    algorithm_config: TD3Model = TD3Model()
    logger_config: LoggerModel = LoggerModel(
        experiment_name="pFedMARL",
        tensorboard_use=True,
        tensorboard_dir=Path(f"{LOG_FOLDER}/tensorboard"),
        mlflow_use=False,
        mlflow_uri="file://" + str(Path(f"{LOG_FOLDER}/mlflow")),
    )
    trainer_config: TrainerModel = TrainerModel(
        max_epochs=200,
        log_every_n_steps=1,
        enable_checkpointing=False,
        reload_dataloaders_every_n_epochs=1,
        # enable_model_summary=True,
    )
    callback_config: CallbackModel = CallbackModel(save_model=False)
