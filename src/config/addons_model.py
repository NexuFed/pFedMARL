from pydantic import BaseModel

class AddonsModel(BaseModel):
    algorithms: list[dict] = []
