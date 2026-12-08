from statistics import mean

import torch
from pesq import pesq
from torchaudio.transforms import Resample

from src.metrics._waveforms import unpadded_waveforms
from src.metrics.base_metric import BaseMetric


class PESQMetric(BaseMetric):
    """Mean PESQ over aligned reference and generated speech."""

    def __init__(self, sample_rate: int, mode: str = "wb", name=None):
        super().__init__(name=name)
        self.mode = mode
        self.target_rate = 16000 if mode == "wb" else 8000
        self.resample = Resample(sample_rate, self.target_rate)

    @torch.no_grad()
    def __call__(
        self, waveform, generated_waveform, waveform_lengths, **batch
    ) -> float:
        reference = waveform.detach().to(device="cpu", dtype=torch.float32)
        generated = generated_waveform.detach().to(device="cpu", dtype=torch.float32)

        return mean(
            pesq(
                self.target_rate,
                self.resample(ref).numpy(),
                self.resample(pred).numpy(),
                self.mode,
            )
            for ref, pred in unpadded_waveforms(waveform_lengths, reference, generated)
        )
