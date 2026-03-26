import logging
from operator import add

import numpy as np
import pandas as pd
import torch

from config.data_model import TrainType
from data.wav_dataset.torch_wav_dataset import WAVDataset

logger = logging.getLogger("data." + __name__)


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
    """
    Deterministic subset selection via round-robin so results are reproducible without RNG.
    Labels can overlap across clusters when labels_per_cluster * num_clusters > num_labels.
    """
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
    """
    Create a 'cluster skew' label distribution matrix.

    Returns:
      - client_to_cluster: shape (num_clients,), integer cluster id per client
      - cluster_to_labels: dict cluster_id -> list of labels emphasized by that cluster
      - proportions: shape (num_clients, num_labels), each row sums to 1
    """
    assert num_clients >= 1 and num_labels >= 2
    assert 1 <= num_clusters <= num_clients
    assert 1 <= labels_per_cluster <= num_labels
    assert alpha_in > 0 and alpha_out >= 0

    rng = np.random.default_rng(seed)

    # Evenly assign clients to clusters (first clusters may have one extra client if not divisible)
    base = num_clients // num_clusters
    rem = num_clients % num_clusters
    sizes = [base + (1 if c < rem else 0) for c in range(num_clusters)]
    client_to_cluster = np.empty(num_clients, dtype=int)
    idx = 0
    for c, size in enumerate(sizes):
        client_to_cluster[idx : idx + size] = c
        idx += size

    # Emphasized labels per cluster (deterministic round-robin)
    cluster_to_labels: dict[int, list[int]] = {
        c: round_robin_labels(num_labels, labels_per_cluster, c)
        for c in range(num_clusters)
    }

    # Build per-client Dirichlet concentration and sample proportions
    proportions = np.zeros((num_clients, num_labels), dtype=float)
    for i in range(num_clients):
        c = client_to_cluster[i]
        conc = np.full(num_labels, alpha_out, dtype=float)
        conc[cluster_to_labels[c]] = alpha_in
        proportions[i] = rng.dirichlet(conc)

    return client_to_cluster, cluster_to_labels, proportions


class MetaDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        meta: pd.DataFrame,
        split_ratio: list[float] = [0.85, 0.1, 0.05],
        create_dataset: bool = False,
        train_split: bool = True,
        label_names: list[str] = None,
        **kwargs,
    ):
        super().__init__()

        self.meta = meta
        self.create_dataset = create_dataset
        self.split_ratio = split_ratio
        if label_names is None:
            self.label_names = meta.columns.tolist()
            logger.warning(
                "No label names provided, using all columns as labels. This may not be intended."
            )
        else:
            self.label_names = label_names

        self.num_classes = {}
        for label_name in self.label_names:
            # Get unique values of the label_name column
            if label_name not in self.meta.columns:
                raise ValueError(
                    f"Label name '{label_name}' not found in meta data columns: {self.meta.columns.tolist()}"
                )
            self.num_classes[label_name] = len(self.meta[label_name].unique())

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

    def update_meta(self, meta: pd.DataFrame):
        self.meta = meta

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
            iidx = self.meta.index.get_loc(idx)  # TODO: Is this always right?
            return self.wav_dataset[iidx], [
                torch.tensor(self.meta.iloc[iidx][name]) for name in self.label_names
            ]
        else:
            return [
                torch.tensor(self.meta.iloc[idx][name]) for name in self.label_names
            ]

    def get_sample(self, iidx=0):
        idx = int(self.meta.index[iidx])
        return self.__getitem__(idx)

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


class SuperDataset(MetaDataset):
    def __init__(
        self,
        meta_data_list: dict[str, pd.DataFrame],
        merge_labels: dict[
            str, dict[str, list[str] | dict[str, dict[str, list[str]]] | bool]
        ] = None,
        **kwargs,
    ):
        self.meta_data_list = meta_data_list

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

                            if not column.any():
                                continue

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
                                conversion_dict[label] = len(label)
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
                            try:
                                new_logits_vectors = self.meta.loc[
                                    self.meta["dataset"] == dataset_name, label
                                ].apply(
                                    lambda x: class_to_vector(
                                        0, x, label, conversion_dict
                                    )
                                )
                            except Exception as e:
                                logger.error(
                                    f"Error converting label '{label}' for dataset '{dataset_name}': {e}"
                                )
                                continue

                            # Element wise addition of lists
                            self.meta.loc[
                                self.meta["dataset"] == dataset_name, label_name
                            ] = old_logits_vectors.combine(
                                new_logits_vectors, lambda x, y: list(map(add, x, y))
                            )

        super().__init__(meta=self.meta, **kwargs)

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

        # matrix = np.random.dirichlet(
        #     np.full(matrix.shape[1], alpha_in), size=matrix.shape[0]
        # )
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

        dataset_names = self.meta["dataset"].unique()

        if multiple_datasets:
            raise NotImplementedError(
                "Multiple datasets not implemented yet. Use key to divide dataset."
            )
            # Assign a probability of how much of each dataset should be in each split

            if not alpha_in:
                dataset_probability = np.ones((num_splits, len(dataset_names)))
            elif isinstance(alpha_in, bool) and alpha_in:
                # The sum of each row should be 1
                dataset_probability = np.random.dirichlet(
                    np.ones(num_splits), size=len(dataset_names)
                )

                # Transpose the matrix so that the rows are the splits
                dataset_probability = dataset_probability.T
            elif isinstance(alpha_in, float):
                dataset_probability = np.ones((num_splits, len(dataset_names)))

                dataset_probability = self._make_uneven(dataset_probability, alpha_in)
                dataset_probability = self._normalize_matrix(
                    dataset_probability, axis=0
                )
        elif key is not None:
            # Assign a probability of how much of each dataset should be in each split
            num_classes = len(self.meta[key].unique())
            dataset_probability = np.ones((num_splits, num_classes))

            if cluster_skew:
                dataset_probability = np.zeros((num_splits, num_classes))
                num_clusters = (
                    num_splits // 3 + 1 if num_clusters is None else num_clusters
                )
                client_to_cluster, cluster_to_labels, dataset_probability = (
                    create_cluster_skew(
                        num_clients=num_splits,
                        num_labels=num_classes,
                        num_clusters=num_clusters,
                        labels_per_cluster=labels_per_cluster,
                        alpha_in=alpha_in,
                        alpha_out=alpha_out,
                        seed=seed,
                    )
                )
            else:
                num_clusters = 1
                labels_per_cluster = num_classes
                client_to_cluster, cluster_to_labels, dataset_probability = (
                    create_cluster_skew(
                        num_clients=num_splits,
                        num_labels=num_classes,
                        num_clusters=num_clusters,
                        labels_per_cluster=labels_per_cluster,
                        alpha_in=alpha_in,
                        alpha_out=alpha_out,
                        seed=seed,
                    )
                )

            dataset_probability = self._normalize_matrix(dataset_probability, axis=0)
        else:
            raise NotImplementedError(
                "Either multiple_datasets=True or key must be provided to divide the dataset."
            )
            # Assign each split to a single dataset. Splits are distributed evenly across the datasets size

            # Get amount of data for each dataset
            dataset_sizes = [
                len(self.meta.loc[self.meta["dataset"] == ds]) for ds in dataset_names
            ]

            # Assign which split should be assigned to which dataset based on the dataset sizes
            dataset_probability = np.zeros((num_splits, len(dataset_names)))

            # How many splits per column in the dataset_probability matrix should have a 1
            dataset_assignments = np.random.multinomial(
                num_splits, pvals=dataset_sizes / np.sum(dataset_sizes)
            )

            for i in range(len(dataset_assignments)):
                for j in range(dataset_assignments[i]):
                    dataset_probability[j][i] = 1

            if alpha_in:
                if isinstance(alpha_in, bool):
                    raise ValueError(
                        "Need to specify the uneven distribution factor e.g. 0.1"
                    )

                dataset_probability = self._make_uneven(dataset_probability, alpha_in)

            dataset_probability = self._normalize_matrix(dataset_probability, axis=0)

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
