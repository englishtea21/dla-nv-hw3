import io

import matplotlib.pyplot as plt
import PIL
from matplotlib.figure import Figure
from torchvision.transforms import ToTensor

plt.switch_backend("agg")  # fix RuntimeError: main thread is not in main loop


def plot_images(imgs, config):
    """
    Combine several images into one figure.

    Args:
        imgs (Tensor): array of images (B X C x H x W).
        config (DictConfig): hydra experiment config.
    Returns:
        image (Tensor): a single figure with imgs plotted side-to-side.
    """
    # name of each img in the array
    names = config.writer.names
    # figure size
    figsize = config.writer.figsize
    fig, axes = plt.subplots(1, len(names), figsize=figsize)
    for i in range(len(names)):
        # channels must be in the last dim
        img = imgs[i].permute(1, 2, 0)
        axes[i].imshow(img)
        axes[i].set_title(names[i])
        axes[i].axis("off")  # we do not need axis
    # To create a tensor from matplotlib,
    # we need a buffer to save the figure
    buf = io.BytesIO()
    fig.tight_layout()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    # convert buffer to Tensor
    image = ToTensor()(PIL.Image.open(buf))

    plt.close()

    return image


def plot_spectrogram(spectrogram, name=None):
    """
    Plot spectrogram

    Args:
        spectrogram (Tensor): spectrogram tensor.
        name (None | str): optional name.
    Returns:
        image (Image): image of the spectrogram
    """
    plt.figure(figsize=(20, 5))
    plt.pcolormesh(spectrogram)
    plt.title(name)
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)

    # convert buffer to Tensor
    image = ToTensor()(PIL.Image.open(buf))

    plt.close()

    return image


def plot_mel_comparison(spectrograms, hop_length, sample_rate):
    """Render two log-mels with the same time and color scales as a PIL image."""
    values = spectrograms.detach().cpu().numpy()
    _, n_mels, n_frames = values.shape
    duration = n_frames * hop_length / sample_rate
    figure = Figure(figsize=(12, 4), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    limits = {"vmin": values.min(), "vmax": values.max()}
    for axis, mel, title in zip(axes, values, ("Original", "Generated"), strict=True):
        panel = axis.imshow(
            mel,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(0, duration, 0, n_mels),
            **limits,
        )
        axis.set(title=title, xlabel="Time (s)")
    axes[0].set_ylabel("Mel bin")
    figure.colorbar(panel, ax=axes, label="Log-mel")
    with io.BytesIO() as buffer:
        figure.savefig(buffer, format="png")
        buffer.seek(0)
        with PIL.Image.open(buffer) as image:
            return image.convert("RGB")
