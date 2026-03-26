from pydantic import BaseModel


class TuneModel(BaseModel):
    n_trials: int = 100
    timeout: int | None = None
    experiment: str | None = None
