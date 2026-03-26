# %% Import
import logging.config
from pathlib import Path
from typing import Optional

import typer
from typing_extensions import Annotated

from config.pydentic_definition import write_example_config
from scripts.env_train import env_train
from scripts.train import train
from utils.logger import LOGGING, print_stats

logging.config.dictConfig(LOGGING)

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
@app.command(name="train", help="Train the model using the configuration file")
def run_train(
    config_path: Annotated[
        Path, typer.Argument(help="Path to the configuration yaml file")
    ],
    checkpoint: Annotated[
        Optional[Path], typer.Option(help="Path to the checkpoint (.ckpt) file")
    ] = None,
    override: Annotated[
        Optional[list[str]],
        typer.Option(help="Nested field overrides (key.path=value)"),
    ] = None,
):
    train(config_path=config_path, checkpoint=checkpoint, override=override)


# %% Define main
@app.command(
    name="env",
    help="Run the pFedMARL federated RL experiment from a configuration file",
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


# %% Define main
if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()

    print_stats()
    app()
