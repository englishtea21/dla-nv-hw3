import json
from hashlib import sha256

from torch import nn
from torchaudio.transforms import MelSpectrogram as AudioMelSpectrogram


class MelSpectrogram(nn.Module):
    """Convert float mono audio [B, T] in [-1, 1] to log-mel [B, M, F].

    The caller supplies audio at sample_rate.
    """

    def __init__(
        self,
        sample_rate,
        n_fft,
        win_length,
        hop_length,
        n_mels,
        f_min,
        f_max,
        power,
        normalized,
        norm,
        mel_scale,
        log_floor,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.log_floor = log_floor
        mel_settings = dict(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=power,
            normalized=normalized,
            norm=norm,
            mel_scale=mel_scale,
            center=True,
            pad_mode="reflect",
        )
        self.transform = AudioMelSpectrogram(**mel_settings)
        settings = json.dumps({**mel_settings, "log_floor": log_floor}, sort_keys=True)
        self.cache_key = sha256(settings.encode()).hexdigest()[:16]

    def forward(self, audio):
        if audio.ndim != 2 or audio.size(-1) <= self.n_fft // 2:
            raise ValueError(
                f"Expected audio [B, T] with T > {self.n_fft // 2} for reflection padding"
            )

        # Centered frames give 1 + T // hop_length frames for an even FFT size.
        return self.transform(audio).clamp_min(self.log_floor).log()
