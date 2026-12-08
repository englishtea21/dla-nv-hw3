import torch

from src.metrics._waveforms import unpadded_waveforms
from src.metrics.base_metric import BaseMetric


class UTMOSMetric(BaseMetric):
    """Mean predicted naturalness MOS from the UTMOS22."""

    def __init__(self, sample_rate: int, device: str = "cpu", name=None):
        super().__init__(name=name)
        self.sample_rate = sample_rate
        self.device = torch.device(device)
        self.model = (
            torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            )
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def __call__(self, generated_waveform, waveform_lengths, **batch) -> float:
        generated = generated_waveform.to(device=self.device, dtype=torch.float32)
        scores = [
            self.model(wave.unsqueeze(0), self.sample_rate)
            for (wave,) in unpadded_waveforms(waveform_lengths, generated)
        ]
        return torch.cat(scores).mean().item()
