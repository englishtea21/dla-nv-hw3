"""HiFi Gan Losses"""

import torch
from torch import nn


def feature_loss(real_features, generated_features):
    return sum(
        (real - generated).abs().mean()
        for real_branch, generated_branch in zip(
            real_features, generated_features, strict=True
        )
        for real, generated in zip(real_branch, generated_branch, strict=True)
    )


def discriminator_loss(real_scores, generated_scores):
    real_losses = []
    fake_losses = []
    for real, generated in zip(real_scores, generated_scores, strict=True):
        real_losses.append((1 - real).square().mean())
        fake_losses.append(generated.square().mean())
    return sum(real_losses), sum(fake_losses)


def generator_loss(generated_scores):
    return sum((1 - generated).square().mean() for generated in generated_scores)


def _mean_score(scores):
    return torch.stack([score.detach().mean() for score in scores]).mean()


class HiFiGANLoss(nn.Module):
    def __init__(
        self,
        mel_loss,
        mel_weight,
        stft_loss,
        fm_weight,
        stft_weight,
    ):
        super().__init__()
        self.mel_loss = mel_loss
        self.stft_loss = stft_loss
        self.fm_weight = fm_weight
        self.stft_weight = stft_weight
        self.mel_weight = mel_weight

    def discriminator(self, mpd_scores, msd_scores):
        mpd_real, mpd_fake = mpd_scores
        msd_real, msd_fake = msd_scores
        loss_d_real, loss_d_fake = discriminator_loss(
            mpd_real + msd_real, mpd_fake + msd_fake
        )
        return {
            "loss_d": loss_d_real + loss_d_fake,
            "loss_d_real": loss_d_real,
            "loss_d_fake": loss_d_fake,
            "score_mpd_real": _mean_score(mpd_real),
            "score_mpd_fake": _mean_score(mpd_fake),
            "score_msd_real": _mean_score(msd_real),
            "score_msd_fake": _mean_score(msd_fake),
        }

    def forward(
        self, generated_scores, real_features, generated_features, real, generated
    ):
        loss_adv = generator_loss(generated_scores)
        loss_fm = feature_loss(real_features, generated_features)
        loss_stft = self.stft_loss(generated, real)["loss"]
        loss_mel = self.mel_loss(generated, real)["loss"]
        loss_g = (
            loss_adv
            + self.fm_weight * loss_fm
            + self.mel_weight * loss_mel
            + self.stft_weight * loss_stft
        )
        losses = {
            "loss_adv": loss_adv,
            "loss_fm": loss_fm,
            "loss_mel": loss_mel,
            "loss_stft": loss_stft,
        }

        return {"loss_g": loss_g, **losses}
