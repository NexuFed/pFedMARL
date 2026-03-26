from pathlib import Path
from typing import Union

from pydantic import BaseModel


class ASTParams(BaseModel):
    patch_size: int = 16
    patch_stride: Union[int, None] = None
    n_layers_encoder: int = 2  # 12
    n_layers_decoder: int = 2  # 12
    encoder_embed_dim: int = 128  # 768
    decoder_embed_dim: int = 128  # 768
    mask_ratio: float = 0.75
    mask_type: str = "patch"  # "patch", "stripe"


class ASTConfigModel(BaseModel):
    lr: float = 1e-3
    batch_size: int = 256  # 128
    module_params: ASTParams = ASTParams()
    backbone_checkpoint: Union[Path, None] = (
        None  # USER_NFS_FOLDER / Path("log/export/version_201/last.ckpt")
    )
    plot_reconstruction: bool = True
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    warmup_epochs: int = 40
    norm_pix_loss: bool = False
    use_mask_loss: bool = False
