from pathlib import Path
from typing import Union

from pydantic import BaseModel


class AEParams(BaseModel):
    fc_units: int = 128  # 128
    latent_dim: int = 8  # 8


class AEConfigModel(BaseModel):
    lr: float = 1e-3
    batch_size: int = 256  # 128
    module_params: AEParams = AEParams()
    backbone_checkpoint: Union[Path, None] = (
        None  # USER_NFS_FOLDER / Path("log/export/version_201/last.ckpt")
    )
