import matplotlib

try:
    matplotlib.use("WebAgg")
except Exception:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

try:
    from umap import UMAP
except ModuleNotFoundError:
    UMAP = None


def plot_tb_projection(features, labels, tb_logger, global_step, tag):
    latent_features = np.array(features)

    tb_logger.add_embedding(
        latent_features,
        metadata=list(zip(*labels.values())),
        metadata_header=labels.keys(),
        label_img=None,
        tag=tag,
        global_step=global_step,
    )


def plot_tb_tsne(
    features,
    labels,
    tb_logger,
    global_step,
    perplexity=30,
    learning_rate=200,
    init="pca",
    max_samples=1000000,
    category="latent",
):
    latent_features = np.array(features)
    # latent_features = latent_features.reshape(latent_features.shape[0], -1)
    if latent_features.ndim > 2:
        latent_features = latent_features.reshape(
            np.prod(latent_features.shape[0:2]), -1
        )
    labels = {
        key: np.array(value).reshape(-1)[0 : latent_features.shape[0]]
        for key, value in labels.items()
    }
    # Set max_samples so np.prod(latent_features.shape) is not bigger than 1.000.000
    max_samples = int(max_samples / np.prod(latent_features.shape[1:]))

    # random suffle
    idx = np.random.permutation(latent_features.shape[0])[:max_samples]
    latent_features = latent_features[idx]

    # Apply TSNE for dimensionality reduction
    tsne = TSNE(
        n_components=2, perplexity=perplexity, learning_rate=learning_rate, init=init
    )
    tsne_features = tsne.fit_transform(latent_features)

    for key in labels.keys():
        fig, ax = plt.subplots()
        ax.scatter(
            tsne_features[:, 0],
            tsne_features[:, 1],
            c=labels[key][idx],
            cmap="viridis",
            alpha=0.5,
        )
        ax.set_title("t-SNE")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        fig.colorbar(
            ax.scatter(
                tsne_features[:, 0],
                tsne_features[:, 1],
                c=labels[key][idx],
                cmap="viridis",
            ),
            ax=ax,
        )
        tb_logger.add_figure(f"t-SNE/{category}/{key}", fig, global_step=global_step)
        plt.close(fig)


def plot_tb_umap(
    features,
    labels,
    tb_logger,
    global_step,
    perplexity=30,
    learning_rate=200,
    init="pca",
    max_samples=1000000,
    category="latent",
):
    if UMAP is None:
        return

    latent_features = np.array(features)
    if latent_features.ndim > 2:
        latent_features = latent_features.reshape(
            np.prod(latent_features.shape[0:2]), -1
        )
    labels = {
        key: np.array(value).reshape(-1)[0 : latent_features.shape[0]]
        for key, value in labels.items()
    }

    # Set max_samples so np.prod(latent_features.shape) is not bigger than 1.000.000
    max_samples = int(max_samples / np.prod(latent_features.shape[1:]))

    # random suffle
    idx = np.random.permutation(latent_features.shape[0])[:max_samples]
    latent_features = latent_features[idx]

    umap_2d = UMAP(n_components=2, init="random")
    umap_features = umap_2d.fit_transform(latent_features)

    for key in labels.keys():
        fig, ax = plt.subplots()
        ax.scatter(
            umap_features[:, 0],
            umap_features[:, 1],
            c=labels[key][idx],
            cmap="viridis",
            alpha=0.5,
        )
        ax.set_title("UMAP")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        fig.colorbar(
            ax.scatter(
                umap_features[:, 0],
                umap_features[:, 1],
                c=labels[key][idx],
                cmap="viridis",
            ),
            ax=ax,
        )
        tb_logger.add_figure(f"UMAP/{category}/{key}", fig, global_step=global_step)
        # fig.savefig(f'umap_{key}.png')
        plt.close(fig)


def plot_tb_reconstruction(
    data,
    reconstructions,
    tb_logger,
    global_step,
    category="reconstruction",
    cmap="magma",
):
    data = data[0].squeeze().cpu()
    reconstructions = reconstructions[0].squeeze().cpu()

    if data.ndim < 2:
        data = data.unsqueeze(0)
    if reconstructions.ndim < 2:
        reconstructions = reconstructions.unsqueeze(0)

    data = data.numpy()
    reconstructions = reconstructions.numpy()

    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(10, 10))

    ax[0].imshow(data, cmap=cmap, aspect="auto", origin="lower")
    ax[0].set_title("Original Image")
    ax[0].axis("off")

    ax[1].imshow(reconstructions, cmap=cmap, aspect="auto", origin="lower")
    ax[1].set_title("Reconstructed Image")
    ax[1].axis("off")

    tb_logger.add_figure(category, fig, global_step)
    plt.close(fig)
