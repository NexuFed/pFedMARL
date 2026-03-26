import logging
from pathlib import Path

from config.pydentic_definition import ConfigModel, parse_config
from environments.baseline import BaselineEnv
from environments.ditto import DittoEnv
from environments.fedavg_env import FedAvgEnv
from environments.global_personal_env import GlobalLocalFederatedEnv
from reinforcement_learning.td3.td3 import TD3Module
from utils.lightning_utils import init_callbacks_plugins, init_seeds, init_trainer
from utils.logger import init_logger

logger = logging.getLogger("model." + __name__)
logging.getLogger("lightning").setLevel(logging.INFO)


def env_train(
    config_path: Path | str | None = None,
    config: ConfigModel | None = None,
    extra_callbacks: list | None = None,
    override: list[str] | None = None,
):
    if config is None and config_path is not None:
        config = parse_config(config_path, override=override)
    elif config is None and config_path is None:
        raise ValueError("Either config or config_path must be provided.")

    type_to_run = config.rl.environment_name
    init_seeds(config.seed)

    if type_to_run in {"pfedmarl", "maddpg_global_local"}:
        env = GlobalLocalFederatedEnv.make_env(
            config_path=config_path,
            config=config,
            **config.rl.environment_config.model_dump(),
        )
    elif type_to_run in {"fedavg", "maddpg_fed_sgd"}:
        env = FedAvgEnv.make_env(
            config=config,
            **config.rl.environment_config.model_dump(),
        )
    elif type_to_run == "baseline":
        env = BaselineEnv.make_env(
            config=config,
            **config.rl.environment_config.model_dump(),
        )
    elif type_to_run == "ditto":
        env = DittoEnv.make_env(
            config=config,
            **config.rl.environment_config.model_dump(),
        )
    else:
        raise ValueError(
            "Environment "
            f"{type_to_run} is not supported. Supported environments: "
            "pfedmarl, fedavg, maddpg_global_local, maddpg_fed_sgd, baseline, ditto."
        )

    if config.rl.algorithm_name == "td3":
        rl_module = TD3Module(envs=env, **config.rl.algorithm_config.model_dump())
    else:
        raise ValueError(
            f"Algorithm {config.rl.algorithm_name} is not supported. Supported algorithms: td3"
        )

    logger_list, model_checkpoint_path = init_logger(
        **config.rl.logger_config.model_dump(),
        config_path=config.config_path,
    )
    callbacks, plugins = init_callbacks_plugins(
        **config.rl.callback_config.model_dump(),
        model_checkpoint_path=model_checkpoint_path,
        extra_callbacks=extra_callbacks,
    )
    trainer = init_trainer(
        callbacks,
        plugins,
        logger_list,
        **config.rl.trainer_config.model_dump(),
        enable_model_summary=True,
    )

    trainer.fit(rl_module)

    results = rl_module.log_test(verbose=True)

    return results
