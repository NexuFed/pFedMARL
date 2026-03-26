import logging
from pathlib import Path

from components.data_creator import DataCreator
from components.device import Device
from config.pydentic_definition import ConfigModel, parse_config

# logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
# logging.getLogger("lightning.pytorch").setLevel(logging.INFO)
logger = logging.getLogger("model." + __name__)


def train(
    config_path: Path | None = None,
    config: ConfigModel | None = None,
    checkpoint: Path = None,
    parent_id: str = None,
    extra_callbacks: list = None,
    override: list[str] = None,
):
    if config is None and config_path is not None:
        config = parse_config(config_path, override=override)
    elif config is None and config_path is None:
        raise ValueError("Either config or config_path must be provided.")

    device = Device(
        config=config,
        parent_id=parent_id,
        client_id=None,
        tags={"type": "solo", "dataset": "all"},
        **config.device.model_dump(),
    )

    device.init_callbacks_plugins()
    device.init_trainer(
        enable_model_summary=device.enable_model_summary,
    )

    ddp_settings = {
        "world_size": device.trainer.world_size,
        "local_rank": device.trainer.local_rank,
        "global_rank": device.trainer.global_rank,
    }

    data_creator = DataCreator(config, ddp_settings=ddp_settings)

    device.init_trainable(
        extra_callbacks=extra_callbacks,
        data_module=data_creator.get_overall_data_module(),
        label_names=data_creator.num_classes,
    )

    device.trainer.fit(
        device.model,
        datamodule=device.data_module,
        ckpt_path=checkpoint,
    )

    results_val = device.validate()
    results_test = device.test()

    return results_test
