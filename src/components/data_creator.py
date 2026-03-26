import logging

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import torch

from config.data_model import TrainType
from config.pydentic_definition import ConfigModel
from data.super_dataset.sub_data_module import SuperDataModule
from data.super_dataset.super_dataset import SuperDataset

logger = logging.getLogger("data." + __name__)


class DataCreator:
    def __init__(
        self,
        config: ConfigModel,
        ddp_settings: dict | None = None,
    ):
        self.config = config

        self.ddp_settings = (
            ddp_settings
            if ddp_settings is not None
            else {
                "world_size": 1,
                "local_rank": 0,
                "global_rank": 0,
            }
        )

        logger.info("Initializing Data Set")

        self.datasets: list[
            torch.utils.data.Dataset | torch.utils.data.ConcatDataset
        ] = []

        for dataset_config in self.config.data.datasets:
            dataset = dataset_config.dataset_class_object()(
                **dataset_config.dataset_params.model_dump(),
            )

            n_datasets = len(self.datasets)

            if hasattr(dataset, "meta"):
                if (
                    dataset_config.max_samples is not None
                    and len(dataset.meta) > dataset_config.max_samples
                ):
                    dataset.meta = dataset.meta.sample(
                        n=dataset_config.max_samples
                    ).reset_index(drop=True)
                self.datasets.append(dataset)
            elif hasattr(dataset, "datasets"):
                if dataset_config.max_samples is not None:
                    for ds in dataset.datasets:
                        if len(ds.meta) > dataset_config.max_samples:
                            ds.meta = ds.meta.sample(
                                n=dataset_config.max_samples
                            ).reset_index(drop=True)
                self.datasets.extend(dataset.datasets)
            else:
                raise ValueError("Invalid dataset")

            for ds in self.datasets[n_datasets:]:
                ds.meta["split"] = (
                    dataset_config.split_type.value
                    if dataset_config.split_type is not (None or TrainType.keep)
                    else ds.meta["split"]
                )
                # Unifie validation names
                ds.meta["split"] = ds.meta["split"].apply(
                    lambda x: TrainType.validation.value if "val" in x else x
                )

        self.dataset_names: dict[str, list[int]] = {}
        for idx, dataset in enumerate(self.datasets):
            if dataset.__class__.__name__ not in self.dataset_names.keys():
                self.dataset_names[dataset.__class__.__name__] = [idx]
            else:
                self.dataset_names[dataset.__class__.__name__].append(idx)

        self.dataset_metadata: dict[str, pd.DataFrame] = {}
        for dataset_name in self.dataset_names:
            self.dataset_metadata[dataset_name] = pd.concat(
                [self.datasets[idx].meta for idx in self.dataset_names[dataset_name]],
                ignore_index=True,
            )

        self.super_dataset = SuperDataset(
            meta_data_list=self.dataset_metadata,
            **self.config.data.super_dataset.model_dump(),
        )

        self.label_names = self.super_dataset.label_names
        self.num_classes = self.super_dataset.num_classes

        if self.config.data.preprocessor.use_preprocessing:
            raise ValueError(
                "The public pFedMARL repo only supports the raw-audio paper path. "
                "Set `data.preprocessor.use_preprocessing=False`."
            )

    def create_data_module(self, dataset: torch.utils.data.Dataset):
        return SuperDataModule(
            datasets=[dataset],
            label_names=self.super_dataset.label_names,
            batch_size=self.config.network.network_params.batch_size,
            **self.config.feature.audio_params.model_dump(),
            **self.config.data.data_loader_settings.model_dump(),
            **self.ddp_settings,
            prepare_functions=[
                ds.prepare_data for ds in self.datasets if hasattr(ds, "prepare_data")
            ],
            weights_classes=self.config.data.weights_classes,
        )

    def divide_dataset(
        self,
        num_subsets: int | None = 1,
        key: str | None = None,
        multiple_datasets: bool = False,
        **kwargs,
    ):
        assert (
            ValueError("Either num_subsets or key should be provided")
            if (num_subsets is None and key is None)
            else True
        )
        assert (
            ValueError("Both num_subsets and key should not be provided")
            if (num_subsets is not None and key is not None)
            else True
        )

        if num_subsets is not None:
            self.super_dataset.divide_dataset(
                num_subsets,
                key=key,
                multiple_datasets=multiple_datasets,
                seed=self.config.seed,
                **kwargs,
            )
        elif key is not None:
            num_subsets = self.super_dataset.divide_dataset_by_key(key=key)

        return num_subsets

    def get_subset(self, subset_idx: int):
        return self.create_data_module(
            self.super_dataset.create_subset_dataset(subset_idx)
        )

    def get_overall_data_module(self):
        return self.create_data_module(self.super_dataset)

    def plot_class_distribution(
        self,
        client_key: str = "assignment",
        label_key: str = "machine",
        figsize=(10, 6),
        scale_factor: float = 1000,
        ax=None,
        title="Class Distribution",
        xlabel=r"Client \$i\$",
        increase_index: bool = False,
        is_subplot: bool = False,
        aspect="equal",
        adversarial_indices: list[int] = [],
        grid: bool = True,
        every_n_ticks: int = 1,
    ):
        df_count = (
            self.super_dataset.meta.groupby([client_key, label_key])
            .size()
            .reset_index(name="count")
        )

        if increase_index:
            df_count[client_key] += 1
            df_count[label_key] += 1

        scale_factor = scale_factor / df_count["count"].max()

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        ax.grid(grid)

        ax.scatter(
            df_count[client_key],
            df_count["machine"],
            s=df_count["count"] * scale_factor,
            c=matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][0],
            alpha=0.7,
            label="Count",
        )
        ax.scatter(
            df_count[df_count[client_key].isin(adversarial_indices)][client_key],
            df_count[df_count[client_key].isin(adversarial_indices)]["machine"],
            s=df_count[df_count[client_key].isin(adversarial_indices)]["count"]
            * scale_factor,
            c=matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][3],
            alpha=0.7,
            label="Adversarial Client",
            # marker="x",
        )
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        clients = df_count[client_key].unique()
        if every_n_ticks > 1:
            ax.set_xticks(clients[::every_n_ticks])
            ax.set_xticklabels(clients[::every_n_ticks].astype(int))
        else:
            ax.set_xticks(clients)
            ax.set_xticklabels(clients.astype(int))

        if not is_subplot:
            ax.set_ylabel(label_key.capitalize())
            if every_n_ticks > 1:
                ax.set_yticks(df_count[label_key].unique()[::every_n_ticks])
                ax.set_yticklabels(df_count[label_key].unique()[::every_n_ticks])
            else:
                ax.set_yticks(df_count[label_key].unique())
                ax.set_yticklabels(df_count[label_key].unique())
        else:
            ax.tick_params(axis="y", labelleft=False)

        # ax.legend(
        #     markerscale=0.5,
        # )
        ax.set_aspect(aspect)
        # fig.tight_layout()
        # plt.show()

        return fig
