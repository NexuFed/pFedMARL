from components.client import Client


class BaseAggregator:
    def __init__(self):
        pass

    def aggregate(self, clients: list[Client]) -> tuple[list[dict], dict]:
        raise NotImplementedError
