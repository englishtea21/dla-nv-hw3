from torch import nn
from torch.nn import functional as F


class MelLoss(nn.Module):
    """L1 distance between the log-mel spectrograms of two waveforms."""

    def __init__(self, mel_transform):
        super().__init__()
        self.mel_transform = mel_transform
        self.min_length = mel_transform.n_fft // 2 + 1

    def forward(self, reconstructed, targets):
        reconstructed = reconstructed.squeeze(1).float()
        targets = targets.squeeze(1).float()
        padding = self.min_length - reconstructed.size(-1)
        if padding > 0:
            reconstructed = F.pad(reconstructed, (0, padding))
            targets = F.pad(targets, (0, padding))
        return {
            "loss": F.l1_loss(
                self.mel_transform(reconstructed), self.mel_transform(targets)
            )
        }
