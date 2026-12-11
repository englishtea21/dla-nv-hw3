from pathlib import Path

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate
from torch.nn.functional import pad

from src.model.vocoder_checkpoint import load_vocoder


@hydra.main(version_base=None, config_path="src/configs", config_name="resynthesis")
@torch.inference_mode()
def main(config):
    generator, mel_config = load_vocoder(config.checkpoint)
    mel = instantiate(mel_config)
    samples, rate = sf.read(config.input_audio, dtype="float32")
    if rate != mel.sample_rate or samples.ndim != 1 or not samples.size:
        raise ValueError(f"Expected non-empty mono audio at {mel.sample_rate} Hz")
    waveform = torch.from_numpy(samples).unsqueeze(0)
    frames = max(samples.size, mel.n_fft // 2 + 1)
    frames = (frames + mel.hop_length - 1) // mel.hop_length
    if samples.size <= mel.n_fft // 2:
        waveform = pad(waveform, (0, frames * mel.hop_length - samples.size))
    output = generator(mel(waveform)[..., :frames])[0, 0, : samples.size]
    path = Path(config.output_audio)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, output.numpy(), rate)


if __name__ == "__main__":
    main()
