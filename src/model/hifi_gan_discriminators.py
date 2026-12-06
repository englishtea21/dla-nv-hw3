from collections.abc import Sequence

from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

_NORMALIZATIONS = {"spectral": spectral_norm, "weight": weight_norm}


class _FeatureDiscriminator(nn.Module):
    def __init__(self, convs, normalization, negative_slope):
        super().__init__()
        if len(convs) < 2:
            raise ValueError(
                "A discriminator branch needs a hidden and an output convolution"
            )
        expected_channels = 1
        for index, conv in enumerate(convs):
            if conv.in_channels != expected_channels:
                raise ValueError(
                    f"layers[{index}].in_channels must be {expected_channels}, "
                    f"got {conv.in_channels}"
                )
            expected_channels = conv.out_channels
        if convs[-1].out_channels != 1:
            raise ValueError("The output convolution must have one output channel")

        normalize = _NORMALIZATIONS[normalization]
        self.convs = nn.ModuleList(normalize(conv) for conv in convs)
        self.activation = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        features = []
        for conv in self.convs[:-1]:
            x = self.activation(conv(x))
            features.append(x)
        x = self.convs[-1](x)
        features.append(x)
        # aggregate scores from feature emb to get a scalar score
        return x.flatten(1).mean(dim=-1), features


class _PeriodDiscriminator(_FeatureDiscriminator):
    def __init__(
        self,
        period,
        layers,
        normalization,
        negative_slope,
    ):
        convs = [
            nn.Conv2d(
                in_channels=layer["in_channels"],
                out_channels=layer["out_channels"],
                kernel_size=(layer["kernel_size"], 1),
                stride=(layer["stride"], 1),
                padding=(layer["padding"], 0),
                groups=layer["groups"],
            )
            for layer in layers
        ]
        super().__init__(convs, normalization, negative_slope)
        self.period = period

    def forward(self, x):
        padding = -x.size(-1) % self.period
        if padding:
            x = F.pad(x, (0, padding), mode="constant", value=0)
        return super().forward(x.reshape(x.size(0), 1, -1, self.period))


class _DiscriminatorEnsemble(nn.Module):
    def __init__(self, discriminators, downsampling):
        super().__init__()
        # using different discriminators for different downsampling degree
        self.discriminators = nn.ModuleList(discriminators)
        self.downsampling = (
            downsampling  # the same downsampling object for each iteration
        )

    def forward(self, real, generated):
        """Return real scores, generated scores, real maps, and generated maps."""
        for waveform in (real, generated):
            if waveform.ndim != 3 or waveform.size(1) != 1 or waveform.size(-1) == 0:
                raise ValueError("Expected non-empty mono waveform [B, 1, T]")

        real_scores, generated_scores = [], []
        real_features, generated_features = [], []
        for i, discriminator in enumerate(self.discriminators):
            # firstly get NOT downsampled inputs for discriminator
            downsample = nn.Identity() if i == 0 else self.downsampling
            real, generated = downsample(real), downsample(generated)
            real_score, real_maps = discriminator(real)
            generated_score, generated_maps = discriminator(generated)
            real_scores.append(real_score)
            generated_scores.append(generated_score)
            real_features.append(real_maps)
            generated_features.append(generated_maps)
        return real_scores, generated_scores, real_features, generated_features


class MultiPeriodDiscriminator(_DiscriminatorEnsemble):
    def __init__(
        self,
        periods,
        layers: Sequence,
        normalization="weight",
        negative_slope=0.1,
    ):
        if not periods or min(periods) < 1:
            raise ValueError("MPD requires positive periods")
        super().__init__(
            [
                _PeriodDiscriminator(period, layers, normalization, negative_slope)
                for period in periods
            ],
            nn.Identity(),
        )


class MultiScaleDiscriminator(_DiscriminatorEnsemble):
    def __init__(
        self,
        layers: Sequence,
        n_scales: int,
        normalization,
        pool_kernel_size=4,
        pool_stride=2,
        pool_padding=2,
        negative_slope=0.1,
    ):
        if n_scales < 1:
            raise ValueError("MSD requires at least one scale")

        discriminators = [
            _FeatureDiscriminator(
                [nn.Conv1d(**layer) for layer in layers], normalization, negative_slope
            )
            for _ in range(n_scales)
        ]
        downsampling = nn.AvgPool1d(pool_kernel_size, pool_stride, padding=pool_padding)

        super().__init__(discriminators, downsampling)
