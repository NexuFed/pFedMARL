import os
from pathlib import Path
from typing import Union

from pydantic import BaseModel


def get_existing_folder(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DATA_FOLDER = Path(
    os.getenv(
        "PFEDMARL_DATA_ROOT",
        str(
            get_existing_folder(
                [
                    Path("/mnt/prisma/data"),
                    Path("/mnt/nvme_nfs/data"),
                    Path("/mnt/nfs/data"),
                    Path("/mnt/data/data"),
                    Path("/mnt/data"),
                    Path("/tmp/pfedmarl_data"),
                ]
            )
        ),
    )
)
LOG_FOLDER = Path(
    os.getenv(
        "PFEDMARL_LOG_ROOT",
        str(
            get_existing_folder(
                [
                    Path("/mnt/local/log_debug"),
                    Path("/mnt/prisma/log_debug"),
                    Path("/mnt/nvme_nfs/log_debug"),
                    Path("/mnt/nvme_nfs/log"),
                    Path("/mnt/nfs/log_debug"),
                    Path("/tmp/pfedmarl_logs"),
                ]
            )
        ),
    )
)


class DataLoaderModel(BaseModel):
    num_workers: Union[int, None] = 8  # 0, null, -1
    prefetch_factor: Union[int, None] = None
    prepare_data_per_node: bool = False
