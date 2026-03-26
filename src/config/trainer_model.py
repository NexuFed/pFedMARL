from typing import Union

from pydantic import BaseModel


class TrainerModel(BaseModel):
    max_epochs: int = 100
    max_steps: int = -1
    max_time: float | None = None
    limit_train_batches: int | float = (
        1.0  # 1.0 for 100%, 0.5 for 50%, int for number of batches
    )
    overfit_batches: int | float = (
        0.0  # 0.0 for 0%, 1 for 1 batch, 0.5 for 50% of the training set
    )
    accelerator: str = "auto"
    devices: int = 1  # -1 for using all available GPUs with DDP
    num_nodes: int = 1
    precision: int = 32
    log_every_n_steps: int = 2
    deterministic: bool = False
    benchmark: Union[bool, None] = None
    enable_checkpointing: bool = True
    fast_dev_run: bool = False
    enable_progress_bar: bool = True
    profiler: Union[str, None] = None  # e.g. "simple"
    reload_dataloaders_every_n_epochs: int = 0
    gradient_clip_val: float | None = None  # e.g. 0.5
    gradient_clip_algorithm: str = "norm"  # "norm" or "value"
    detect_anomaly: bool = False
    # enable_model_summary: bool = True


class CallbackModel(BaseModel):
    async_logging: bool = False
    save_model: bool = True
