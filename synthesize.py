from pathlib import Path

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.model.vocoder_checkpoint import load_vocoder


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
@torch.inference_mode()
def main(config):
    if (config.dataset_dir is None) == (config.text is None):
        raise ValueError("Provide exactly one of dataset_dir or text")
    records = (
        instantiate(config.dataset)
        if config.text is None
        else [("prompt", str(config.text))]
    )
    generator, mel_config = load_vocoder(config.checkpoint)
    if mel_config != OmegaConf.to_container(config.mel, resolve=True):
        raise ValueError("Checkpoint mel settings differ from Tacotron 2 mel settings")
    acoustic_model = instantiate(config.acoustic_model)
    generator.to(config.acoustic_model.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for utterance_id, text in records:
        waveform = generator(acoustic_model(text))[0, 0].cpu().numpy()
        sf.write(
            output_dir / f"{utterance_id}.wav", waveform, mel_config["sample_rate"]
        )


if __name__ == "__main__":
    main()
