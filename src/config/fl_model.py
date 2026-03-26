from enum import Enum

from pydantic import BaseModel


class AdversaryType(str, Enum):
    WEIGHT_UPDATE = "weight_update"
    FEATURE_NOISE = "feature_noise"


class AdversarialModel(BaseModel):
    num_adversaries: int = 1
    adversary_strength: float = 1.0
    adversary_type: AdversaryType = AdversaryType.WEIGHT_UPDATE


class DistributionModel(BaseModel):
    alpha_in: float = 2.0
    alpha_out: float = 0.0
    labels_per_cluster: int = 3
    num_clusters: int | None = None
    cluster_skew: bool = False


class FederatedLearningModel(BaseModel):
    max_rounds: int = 100
    client_key: str | None = "machine"
    num_clients: int | None = 7
    multiple_datasets: bool = False
    use_gradients: bool = False
    adversarial: AdversarialModel | None = AdversarialModel()
    distribution: DistributionModel = DistributionModel()
