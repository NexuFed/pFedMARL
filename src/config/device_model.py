from pydantic import BaseModel


class DeviceModel(BaseModel):
    verbose: bool = True
    fast: bool = False
    enable_model_summary: bool = True
    progress_bar: bool = True
