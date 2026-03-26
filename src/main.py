# %% Import
import logging.config
from pathlib import Path
from typing import Optional

import typer
from typing_extensions import Annotated

from config.config_model import write_example_config
from scripts.rl import env_train
from utils.logger import LOGGING, print_stats

logging.config.dictConfig(LOGGING)

logger = logging.getLogger("main." + __name__)

app = typer.Typer()


# %%
@app.command(name="create-config", help="Create an example configuration file")
def create_example_config(
    output_path: Annotated[
        Path, typer.Option(help="Path to the output example config yaml file")
    ] = Path(".config/example_config.yaml"),
):
    write_example_config(output_path)


# %% Define main
@app.command(
    name="env",
    help="Train the Environment with aggregator using the configuration file",
)
def run_env(
    config_path: Annotated[
        Path, typer.Argument(help="Path to the configuration yaml file")
    ],
    override: Annotated[
        Optional[list[str]],
        typer.Option(help="Nested field overrides (key.path=value)"),
    ] = None,
):
    env_train(
        config_path=config_path,
        override=override,
    )


@app.command(
    name="rl",
    help="Train the RL-controlled environment using the configuration file",
)
def run_rl(
    config_path: Annotated[
        Path, typer.Argument(help="Path to the configuration yaml file")
    ],
    override: Annotated[
        Optional[list[str]],
        typer.Option(help="Nested field overrides (key.path=value)"),
    ] = None,
):
    env_train(
        config_path=config_path,
        override=override,
    )


# %% Define main
if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()

    print_stats()
    app()

    logger.info("Finished successfully.")
