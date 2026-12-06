from math import prod

from torch import nn
from torch.nn.utils.parametrizations import weight_norm


def _normalized_conv(conv, init_std):
    nn.init.normal_(conv.weight, std=init_std)
    return weight_norm(conv)


def _validate_conv_chain(input_conv, upsampling, output_conv, hop_length):
    if not upsampling or prod(conv.stride[0] for conv in upsampling) != hop_length:
        raise ValueError("Upsampling strides must multiply to hop_length")

    channels = input_conv.out_channels
    for conv in [*upsampling, output_conv]:
        if conv.in_channels != channels:
            raise ValueError(
                f"Expected {channels} input channels, got {conv.in_channels}"
            )
        channels = conv.out_channels
    if output_conv.out_channels != 1:
        raise ValueError("The output convolution must have one output channel")

    for conv in (input_conv, output_conv):
        receptive_field = conv.dilation[0] * (conv.kernel_size[0] - 1)
        if conv.stride[0] != 1 or 2 * conv.padding[0] != receptive_field:
            raise ValueError("Input and output convolutions must preserve length")

    for conv in upsampling:
        receptive_field = conv.dilation[0] * (conv.kernel_size[0] - 1)
        if (
            receptive_field + conv.output_padding[0] + 1
            != conv.stride[0] + 2 * conv.padding[0]
        ):
            raise ValueError("Each upsampling layer must multiply length by its stride")


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations, slope, init_std):
        super().__init__()
        self.layers = nn.ModuleList()
        for rates in dilations:
            convs = []
            for rate in rates:
                conv = nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    dilation=rate,
                    padding=(kernel_size // 2) * rate,
                )
                convs.extend((nn.LeakyReLU(slope), _normalized_conv(conv, init_std)))
            self.layers.append(nn.Sequential(*convs))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x


class MultiReceptiveFieldFusion(nn.Module):
    def __init__(self, channels, branches, slope, init_std):
        super().__init__()
        self.branches = nn.ModuleList(
            ResidualBlock(channels, **branch, slope=slope, init_std=init_std)
            for branch in branches
        )

    def forward(self, x):
        return sum(branch(x) for branch in self.branches) / len(self.branches)


class Generator(nn.Module):
    """Convert mel [B, M, F] to waveform [B,1,F * hop_length]"""

    def __init__(
        self,
        hop_length,
        input_layer,
        upsampling_layers,
        residual_branches,
        output_layer,
        negative_slope=0.1,
        output_negative_slope=0.01,
        init_std=0.01,
    ):
        super().__init__()
        input_conv = nn.Conv1d(**input_layer)
        upsampling = [nn.ConvTranspose1d(**layer) for layer in upsampling_layers]
        output_conv = nn.Conv1d(**output_layer)
        _validate_conv_chain(input_conv, upsampling, output_conv, hop_length)
        self.n_mels = input_conv.in_channels
        self.input_conv = weight_norm(input_conv)
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.LeakyReLU(negative_slope),
                _normalized_conv(conv, init_std),
                MultiReceptiveFieldFusion(
                    conv.out_channels, residual_branches, negative_slope, init_std
                ),
            )
            for conv in upsampling
        )
        self.output = nn.Sequential(
            nn.LeakyReLU(output_negative_slope),
            _normalized_conv(output_conv, init_std),
            nn.Tanh(),
        )

    def forward(self, mel):
        if mel.ndim != 3 or mel.size(1) != self.n_mels or mel.size(-1) == 0:
            raise ValueError(f"Expected non-empty mel with shape [B, {self.n_mels}, F]")
        x = self.input_conv(mel)
        for stage in self.stages:
            x = stage(x)
        return self.output(x)
