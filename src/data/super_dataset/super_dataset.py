import logging
from operator import add

import numpy as np
import pandas as pd
import torch

from config.data_model import TrainType
from data.wav_dataset.torch_wav_dataset import WAVDataset

if "lightning.pytorch" in logging.Logger.manager.loggerDict:
    logger = logging.getLogger("lightning.pytorch")
else:
    logger = logging.getLogger(__name__)


def update_list(x, index):
    x[index] = x[index] + 1.0
    return x


def class_to_vector(x, value, label, conversion_dict):
    x = [0.0] * len(conversion_dict)
    if label in conversion_dict:
        if value < 0:
            pass
        x[conversion_dict[label]] += (
            value  # TODO what should I do with lists here, like with "condition" label
        )
    elif isinstance(value, list):
        for i in range(len(value)):
            x[conversion_dict[label + "_" + str(i)]] += value[i]
    else:
        x[conversion_dict[label + "_" + str(float(value))]] += 1.0
    return x


def round_robin_labels(
    num_labels: int, labels_per_cluster: int, cluster_id: int
) -> list[int]:
    return [
        (cluster_id * labels_per_cluster + i) % num_labels
        for i in range(labels_per_cluster)
    ]


def create_cluster_skew(
    num_clients: int,
    num_labels: int,
    num_clusters: int,
    labels_per_cluster: int,
    alpha_in: float = 5.0,
    alpha_out: float = 0.0,
    seed: int | None = None,
) -> tuple[np.ndarray, dict[int, list[int]], np.ndarray]:
    assert num_clients >= 1 and num_labels >= 2
    assert 1 <= num_clusters <= num_clients
    assert 1 <= labels_per_cluster <= num_labels
    assert alpha_in > 0 and alpha_out >= 0

    rng = np.random.default_rng(seed)

    base = num_clients // num_clusters
    rem = num_clients % num_clusters
    sizes = [base + (1 if c < rem else 0) for c in range(num_clusters)]
    client_to_cluster = np.empty(num_clients, dtype=int)
    idx = 0
    for cluster_idx, size in enumerate(sizes):
        client_to_cluster[idx : idx + size] = cluster_idx
        idx += size

    cluster_to_labels: dict[int, list[int]] = {
        cluster_idx: round_robin_labels(num_labels, labels_per_cluster, cluster_idx)
        for cluster_idx in range(num_clusters)
    }

    proportions = np.zeros((num_clients, num_labels), dtype=float)
    for client_idx in range(num_clients):
        cluster_idx = client_to_cluster[client_idx]
        concentration = np.full(num_labels, alpha_out, dtype=float)
        concentration[cluster_to_labels[cluster_idx]] = alpha_in
        proportions[client_idx] = rng.dirichlet(concentration)

    return client_to_cluster, cluster_to_labels, proportions


class MetaDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        meta: pd.DataFrame,
        split_ratio: list[float] = [0.85, 0.1, 0.05],
        create_dataset: bool = False,
        train_split: bool = True,
        label_names: list[str] | None = None,
        **kwargs,
    ):
        super().__init__()

        self.meta = meta
        self.create_dataset = create_dataset
        self.split_ratio = split_ratio
        self.label_names = label_names if label_names is not None else meta.columns.tolist()
        self.num_classes = {}
        for label_name in self.label_names:
            if label_name not in self.meta.columns:
                raise ValueError(
                    f"Label name '{label_name}' not found in meta data columns: {self.meta.columns.tolist()}"
                )
            column = self.meta[label_name].dropna()
            if column.empty:
                self.num_classes[label_name] = 0
                continue

            first_value = column.iloc[0]
            if isinstance(first_value, (list, np.ndarray)):
                self.num_classes[label_name] = len(first_value)
            else:
                self.num_classes[label_name] = len(column.unique())
        self.wav_dataset_args = kwargs

        # Set category for training (train 85 %/ val 10% / test 5%) as int 0, 1, 2 and new column "split"
        if train_split:
            assert sum(split_ratio) == 1, "Split ratio must sum to 1"
            self.split_meta(split_ratio)

        if self.create_dataset:
            file_list = self.meta["file"].tolist()
            self.wav_dataset = WAVDataset(
                wav_files=file_list,
                **self.wav_dataset_args,
            )

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        if self.create_dataset:
            return self.wav_dataset[idx], [
                torch.tensor(self.meta.iloc[idx][name]) for name in self.label_names
            ]
        else:
            return [
                torch.tensor(self.meta.iloc[idx][name]) for name in self.label_names
            ]

    def split_meta(self, split_ratio: list[float]):
        # Split fit into train and validation
        self.meta.loc[
            self.meta.loc[self.meta["split"] == TrainType.fit.value]
            .sample(frac=split_ratio[1])
            .index,
            "split",
        ] = TrainType.validation.value
        self.meta.loc[self.meta["split"] == TrainType.fit.value, "split"] = (
            TrainType.train.value
        )

        # Split all into train, test and validation
        self.meta.loc[
            self.meta.loc[self.meta["split"] == TrainType.all.value]
            .sample(frac=split_ratio[1])
            .index,
            "split",
        ] = TrainType.validation.value
        self.meta.loc[
            self.meta.loc[self.meta["split"] == TrainType.all.value]
            .sample(frac=split_ratio[2])
            .index,
            "split",
        ] = TrainType.test.value
        self.meta.loc[self.meta["split"] == TrainType.all.value, "split"] = (
            TrainType.train.value
        )

    def update_meta(self, meta: pd.DataFrame):
        self.meta = meta

        if self.create_dataset:
            file_list = self.meta["file"].tolist()
            self.wav_dataset = WAVDataset(
                wav_files=file_list,
                **self.wav_dataset_args,
            )

    def get_sample(self, idx: int = 0):
        return self.__getitem__(idx)


class SuperDataset(MetaDataset):
    def __init__(
        self,
        meta_data_list: dict[str, pd.DataFrame],
        label_names: list[str],
        merge_labels: dict[
            str, dict[str, list[str] | dict[str, dict[str, list[str]]] | bool]
        ] = None,
        **kwargs,
    ):
        self.meta_data_list = meta_data_list
        self.label_names = label_names

        # Create merged meta data
        self.meta = pd.DataFrame()

        for dataset, meta_data in meta_data_list.items():
            meta_data["dataset"] = dataset
            self.meta = pd.concat([self.meta, meta_data], ignore_index=True)

        if merge_labels is not None:
            for label_name, merge_label_names in merge_labels.items():
                logits = merge_label_names["logits"]
                merge_label_names = merge_label_names["columns"]
                if not logits:
                    for dataset in meta_data_list.keys():
                        meta_data_idx = (
                            self.meta.where(self.meta["dataset"] == dataset)["dataset"]
                            .dropna()
                            .index
                        )
                        self.meta.loc[meta_data_idx, label_name] = self.meta.loc[
                            meta_data_idx, merge_label_names
                        ].apply(
                            lambda row: dataset
                            + "_"
                            + "_".join(row.values.astype(str)),
                            axis=1,
                        )
                    # Change unique labels to int
                    self.meta[label_name] = pd.Categorical(self.meta[label_name])
                    self.meta[label_name] = self.meta[label_name].cat.codes.astype(
                        float
                    )

                    logger.info(
                        f"Merge labels: {merge_label_names} to '{label_name}': {self.meta[label_name].unique()}"
                    )
                else:
                    # Create new list with number of unique labels across all datasets
                    conversion_dict = {}
                    for dataset_name, label_names in merge_label_names.items():
                        for label in label_names:
                            column = self.meta.loc[
                                self.meta["dataset"] == dataset_name, label
                            ]
                            if isinstance(column.iloc[0], list) or isinstance(
                                column.iloc[0], np.ndarray
                            ):
                                num_classes = len(column.iloc[0])
                            else:
                                num_classes = column.nunique()

                            if (
                                label not in conversion_dict
                                and num_classes <= 2
                                and not isinstance(column.iloc[0], list)
                            ):
                                conversion_dict[label] = len(conversion_dict)
                            elif isinstance(column.iloc[0], list):
                                for i in range(num_classes):
                                    conversion_dict[label + "_" + str(i)] = len(
                                        conversion_dict
                                    )
                            else:
                                for i in column.unique():
                                    conversion_dict[label + "_" + str(float(i))] = len(
                                        conversion_dict
                                    )
                    self.meta.loc[:, label_name] = np.zeros(
                        (len(self.meta), len(conversion_dict))
                    ).tolist()
                    # Set 1.0 where the label is present
                    for dataset_name in merge_label_names.keys():
                        for label in merge_label_names[dataset_name]:
                            # Convert all labels to single one hot
                            old_logits_vectors = self.meta.loc[
                                self.meta["dataset"] == dataset_name, label_name
                            ]

                            new_logits_vectors = self.meta.loc[
                                self.meta["dataset"] == dataset_name, label
                            ].apply(
                                lambda x: class_to_vector(0, x, label, conversion_dict)
                            )

                            # Element wise addition of lists
                            self.meta.loc[
                                self.meta["dataset"] == dataset_name, label_name
                            ] = old_logits_vectors.combine(
                                new_logits_vectors, lambda x, y: list(map(add, x, y))
                            )

        super().__init__(meta=self.meta, label_names=self.label_names, **kwargs)

    def get_single_dataset(self, idx):
        return self.meta_data_list[idx]

    def _make_uneven(self, matrix, alpha_in):
        # Adjust dataset_probability to be unevenly distributed across the splits
        for i in range(len(matrix)):
            for j in range(len(matrix[i])):
                matrix[i][j] *= np.clip(
                    0.5 + np.random.uniform(-alpha_in, alpha_in),
                    a_min=0,
                    a_max=None,
                )
        return matrix

    def _normalize_matrix(self, matrix, axis=0):
        # Normalize the dataset_probability so the columns (dataset distributed over splits) sum to 1
        matrix = matrix / np.sum(matrix, axis=axis)
        return np.nan_to_num(matrix)

    def divide_dataset_by_key(
        self,
        key: str,
    ):
        for split_indices, key_value in enumerate(self.meta[key].unique()):
            self.meta.loc[self.meta[key] == key_value, "assignment"] = split_indices

        return len(self.meta["assignment"].unique())

    def divide_dataset(
        self,
        num_splits: int,
        key: str | None = None,
        multiple_datasets: bool = False,
        alpha_in: bool | float = False,
        alpha_out: float = 0.0,
        cluster_skew: bool = True,
        labels_per_cluster: int = 3,
        num_clusters: int | None = None,
        seed: int | None = None,
    ):
        """Divide the dataset into num_splits number of splits."""

        if seed is not None:
            np.random.seed(seed)

        dataset_names = self.meta["dataset"].unique()

        if multiple_datasets:
            raise NotImplementedError(
                "Multiple datasets not implemented yet. Use key to divide dataset."
            )
        elif key is not None:
            num_classes = len(self.meta[key].unique())

            if cluster_skew:
                num_clusters = (
                    num_splits // 3 + 1 if num_clusters is None else num_clusters
                )
                _, _, dataset_probability = create_cluster_skew(
                    num_clients=num_splits,
                    num_labels=num_classes,
                    num_clusters=num_clusters,
                    labels_per_cluster=labels_per_cluster,
                    alpha_in=alpha_in,
                    alpha_out=alpha_out,
                    seed=seed,
                )
            else:
                num_clusters = 1
                labels_per_cluster = num_classes
                _, _, dataset_probability = create_cluster_skew(
                    num_clients=num_splits,
                    num_labels=num_classes,
                    num_clusters=num_clusters,
                    labels_per_cluster=labels_per_cluster,
                    alpha_in=alpha_in,
                    alpha_out=alpha_out,
                    seed=seed,
                )

            dataset_probability = self._normalize_matrix(dataset_probability, axis=0)
        else:
            raise NotImplementedError(
                "Either multiple_datasets=True or key must be provided to divide the dataset."
            )

        # Shuffle
        if not cluster_skew:
            np.random.shuffle(dataset_probability)

        # Assign the split index to the meta data
        self.assign_subset(dataset_probability, key=key)

    def assign_subset(self, dataset_probability: np.ndarray, key: str | None = None):
        """Assign the dataset to a subset based on the dataset_probability matrix."""
        key = key if key is not None else "dataset"

        num_splits = dataset_probability.shape[0]
        dataset_names = self.meta[key].unique()

        self.meta.loc[:, "assignment"] = -1
        for ds_index, ds in enumerate(dataset_names):
            dataset_indices = self.meta.loc[self.meta[key] == ds].index

            split_probabilities = dataset_probability[:, ds_index]

            # Random split the dataset_indices into num_splits based on the split_probabilities
            split_indices = np.random.choice(
                num_splits, size=len(dataset_indices), p=split_probabilities
            )

            # self.meta["assignment"].loc[self.meta["dataset"] == ds] = split_indices
            self.meta.loc[self.meta[key] == ds, "assignment"] = split_indices

    def create_subset_dataset(self, idx: int, train_split: bool = True):
        """Create a subset dataset based on the assignment column."""
        subset_meta = self.meta.loc[self.meta["assignment"] == idx]

        return MetaDataset(
            meta=subset_meta,
            create_dataset=self.create_dataset,
            split_ratio=self.split_ratio,
            train_split=train_split,
            label_names=self.label_names,
            **self.wav_dataset_args,
        )

    def get_subset(
        self,
        datasets: list[str],
        class_prob: dict[str, float] | list[float] | None = None,
        meta_filter: dict[str, list[str]] | None = None,
        exclusive: bool = False,
    ):
        """Get a subset of the dataset based on the restrictions.

        Args:
            datasets: list of dataset names that should be included in the subset
            class_prob: dict of class probabilities for each dataset
            meta_filter: dict of filters for each dataset. The key is the column name and the value is the list of values to keep.
            exclusive: if True, only samples are only allowed to be in one subset. If this method is called multiple times with exclusive=True, the subsets will be exclusive to each other.
        """
        raise NotImplementedError
