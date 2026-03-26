from typing import Union

from pydantic import BaseModel


class TrainerModel(BaseModel):
    max_epochs: int = 100
    max_steps: int = -1
    max_time: float | None = None
    limit_train_batches: int | float = 1.0
    overfit_batches: int | float = 0.0
    accelerator: str = "auto"
    devices: int = 1
    num_nodes: int = 1
    precision: int = 32
    log_every_n_steps: int = 2
    deterministic: bool = False
    benchmark: Union[bool, None] = None
    enable_checkpointing: bool = True
    fast_dev_run: bool = False
    enable_progress_bar: bool = True
    profiler: Union[str, None] = None
    reload_dataloaders_every_n_epochs: int = 0
    gradient_clip_val: float | None = None
    gradient_clip_algorithm: str = "norm"
    detect_anomaly: bool = False


class CallbackModel(BaseModel):
    async_logging: bool = False
    save_model: bool = True
