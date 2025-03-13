import numpy as np
import matplotlib.pyplot as plt
import umap
import wandb
import torch
from sklearn.linear_model import LogisticRegression, SGDClassifier


def plot_queue_umap(
    queue_feats, queue_labels, num_classes, counter, logger, pick=10, subsample=5000
):
    """
    Plot the UMAP of the queue features.

    Parameters
    ----------
    queue_feats : np.ndarray
        The queue features.
    queue_labels : np.ndarray
        The queue labels.
    num_classes : int
        The number of classes.
    counter : int
        The counter for the plot (e.g., current step).
    logger : wandb.Logger
        The wandb logger.
    pick : int
        The number of classes to pick.
    """
    # Only run on the main process in distributed mode.
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    # Randomly pick `pick` classes out of the available ones.
    idx = np.random.choice(num_classes, pick, replace=False)

    # Concatenate features and labels for the selected classes.
    selected_feats = np.concatenate(
        [queue_feats[queue_labels == i] for i in idx], axis=0
    )
    selected_labels = np.concatenate(
        [queue_labels[queue_labels == i] for i in idx], axis=0
    )

    # Apply UMAP to reduce dimensionality.
    reducer = umap.UMAP(n_jobs=-1)
    embedding = reducer.fit_transform(selected_feats)

    # Create a new figure.
    fig, ax = plt.subplots(figsize=(12, 10))
    for i in idx:
        mask = selected_labels == i
        ax.scatter(embedding[mask, 0], embedding[mask, 1], label=str(i))

    ax.legend(loc="lower right")
    ax.set_title(f"Queue UMAP at Step {counter}")

    # Save the figure locally (optional).
    save_path = f"./plots/queue_umap_{counter}.png"
    fig.savefig(save_path)

    # Log the figure to wandb using the logger.
    logger.experiment.log({"queue_umap": wandb.Image(fig)})

    # Close the figure to free up memory.
    plt.close(fig)

    # create a a logistic regression on queue feats
    # clf = SGDClassifier(loss="log_loss", max_iter=5000, tol=1e-3, n_jobs=-1)
    # clf.fit(queue_feats, queue_labels)
    # accuracy = clf.score(queue_feats, queue_labels)
    if queue_feats.shape[0] > subsample:
        idx = np.random.choice(queue_feats.shape[0], subsample, replace=False)
        sub_feats = queue_feats[idx]
        sub_labels = queue_labels[idx]
    else:
        sub_feats = queue_feats
        sub_labels = queue_labels
    reg = LogisticRegression(max_iter=1000, n_jobs=-1)
    reg.fit(sub_feats, sub_labels)
    # calculate the accuracy
    accuracy = reg.score(sub_feats, sub_labels)
    # log
    logger.experiment.log({"contrastive feats accuracy": accuracy})


DEFAULT_CHANNELS = (0, 1, 2, 3, 4, 5)
RGB_MAP = {
    0: {"rgb": np.array([19, 0, 249]), "range": [0, 51]},
    1: {"rgb": np.array([42, 255, 31]), "range": [0, 107]},
    2: {"rgb": np.array([255, 0, 25]), "range": [0, 64]},
    3: {"rgb": np.array([45, 255, 252]), "range": [0, 191]},
    4: {"rgb": np.array([250, 0, 253]), "range": [0, 89]},
    5: {"rgb": np.array([254, 255, 40]), "range": [0, 191]},
}


def rescale_intensity(
    arr: torch.Tensor, bounds=(0.5, 99.5), out_range=(0.0, 1.0)
) -> torch.Tensor:
    arr = arr.float() / 255
    sample = arr.flatten()[::100]
    percentiles = torch.quantile(
        sample, torch.tensor([bounds[0] / 100.0, bounds[1] / 100.0])
    )
    arr = torch.clamp(arr, percentiles[0], percentiles[1])
    arr = (arr - percentiles[0]) / (percentiles[1] - percentiles[0])
    arr = arr * (out_range[1] - out_range[0]) + out_range[0]
    return arr


def to_rgb(img: torch.Tensor, dtype=torch.float32) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Reference: https://github.com/recursionpharma/rxrx1-utils/blob/d34b2b0db0af1cb4fe357573bb8de76bd042b34f/rxrx/io.py#L61
    Converts a typical photosynthetic image into RGB, assuming the 6-channel cellpaint standard.
    NOTE: to run on CUDA, use the float16 dtype (default assumption); to run on CPU, requires float32.
    """
    num_channels_required = 6
    b, num_channels, length, width = img.shape  # b x c x l x w
    prepped_img = torch.zeros(
        b, num_channels_required, length, width, dtype=img.dtype, device=img.device
    )
    if num_channels < num_channels_required:
        prepped_img[:, :num_channels, :, :] += img
    elif num_channels > num_channels_required:
        prepped_img += img[:, :num_channels_required, :, :]
    else:
        prepped_img += img
    # color mapping
    red = [1, 0, 0]
    green = [0, 1, 0]
    blue = [0, 0, 1]
    yellow = [1, 1, 0]
    magenta = [1, 0, 1]
    cyan = [0, 1, 1]
    rgb_map = torch.tensor(
        [blue, green, red, cyan, magenta, yellow],
        dtype=dtype,
        device=prepped_img.device,
    )
    rgb_img: torch.FloatTensor = (
        torch.einsum(  # type: ignore[assignment]
            "nchw,ct->nthw",
            prepped_img.to(dtype=dtype),
            rgb_map,
        )
        / 3.0
    )
    _max = rgb_img.max().item()
    _min = rgb_img.min().item()
    return rescale_intensity(rgb_img, bounds=(0.1, 99.9))


def convert_tensor_to_rgb(t, channels=DEFAULT_CHANNELS, vmax=255, rgb_map=RGB_MAP):
    """
    Converts and returns the image data as RGB image

    Parameters
    ----------
    t : np.ndarray
        original image data
    channels : list of int
        channels to include
    vmax : int
        the max value used for scaling
    rgb_map : dict
        the color mapping for each channel
        See rxrx.io.RGB_MAP to see what the defaults are.

    Returns
    -------
    np.ndarray the image data of the site as RGB channels
    """
    colored_channels = []
    for i, channel in enumerate(channels):
        x = (t[:, :, i] / vmax) / (
            (rgb_map[channel]["range"][1] - rgb_map[channel]["range"][0]) / 255
        ) + rgb_map[channel]["range"][0] / 255
        x = np.where(x > 1.0, 1.0, x)
        x_rgb = np.array(
            np.outer(x, rgb_map[channel]["rgb"]).reshape(512, 512, 3), dtype=int
        )
        colored_channels.append(x_rgb)
    im = np.array(np.array(colored_channels).sum(axis=0), dtype=int)
    im = np.where(im > 255, 255, im)
    return im


def vectorized_convert_tensor_to_rgb(
    t, channels=DEFAULT_CHANNELS, vmax=255, rgb_map=RGB_MAP
):
    """
    Vectorized conversion and returns the image data as RGB image

    Parameters
    ----------
    t : np.ndarray
        original batch of image data
    channels : list of int
        channels to include
    vmax : int
        the max value used for scaling
    rgb_map : dict
        the color mapping for each channel
        See rxrx.io.RGB_MAP to see what the defaults are.

    Returns
    -------
    np.ndarray
    The converted image data as an array of shape (B, 3, H, W) with values in [0, 255].
    """
    B, C, H, W = t.shape
    n_channels = len(channels)
    t_selected = t[:, channels, :, :]
    factors = np.array(
        [
            ((rgb_map[channel]["range"][1] - rgb_map[channel]["range"][0]) / 255)
            for channel in channels
        ]
    )
    offsets = np.array([rgb_map[channel]["range"][0] / 255 for channel in channels])
    factors = factors.reshape(1, n_channels, 1, 1)
    offsets = offsets.reshape(1, n_channels, 1, 1)
    rgb_map_channels = np.array([rgb_map[channel]["rgb"] for channel in channels])
    x = (t_selected / vmax) / factors + offsets
    x = np.where(x > 1.0, 1.0, x)
    x_rgb = np.array(np.einsum("bchw,cp->bcphw", x, rgb_map_channels), dtype=int)
    im = np.array(x_rgb.sum(axis=1), dtype=int)
    im = np.where(im > 255, 255, im)
    return im


if __name__ == "__main__":
    # sample = np.random.randint(low=0, high=255, size=16 * 6 * 512 * 512).reshape(
    #     6, 16, 512, 512
    # )

    # # test the functions if they return the same result
    # im_res = []
    # sample_weird = sample.transpose(0, 2, 3, 1)
    # for img in sample_weird:
    #     im_res.append(convert_tensor_to_rgb(img))
    # im = np.array(im_res)
    # im = np.transpose(im, (0, 3, 1, 2))
    # im_vec = vectorized_convert_tensor_to_rgb(sample)
    # assert np.allclose(im, im_vec), "The two functions do not return the same result."
    # print("The two functions return the same result.")
    queue_feats = np.random.randn(64, 512)
    queue_labels = np.random.randint(0, 15, (64,))
    num_classes = 15
    counter = 0
    logger = None

    plot_queue_umap(queue_feats, queue_labels, num_classes, counter, logger, pick=10)
