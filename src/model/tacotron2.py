import torch
from hydra.utils import to_absolute_path
from speechbrain.inference.TTS import Tacotron2
from speechbrain.utils.fetching import FetchConfig


class Tacotron2Adapter:
    """Generate an unpadded log-mel [1, M, F] from one transcription."""

    def __init__(self, source, revision, savedir, device, max_decoder_steps=1000):
        self.model = Tacotron2.from_hparams(
            source=source,
            savedir=to_absolute_path(savedir),
            fetch_config=FetchConfig(revision=revision),
            overrides={"max_decoder_steps": max_decoder_steps},
            run_opts={"device": device},
        )

    @torch.no_grad()
    def __call__(self, text):
        text = text.strip()
        if not text:
            raise ValueError("Tacotron 2 requires a non-empty transcription")

        mel, lengths, _ = self.model.encode_text(text)
        return mel[..., : int(lengths[0])]
