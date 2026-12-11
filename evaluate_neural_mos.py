import csv
from pathlib import Path
from statistics import mean

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate
from torchaudio.functional import resample


@hydra.main(
    version_base=None, config_path="src/configs", config_name="evaluate_neural_mos"
)
def main(config):
    paths = sorted(Path(config.input_dir).glob("*.wav"))
    if not paths:
        raise ValueError(f"No WAV files in {config.input_dir}")

    metric = instantiate(config.metric)
    scores = []
    for path in paths:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        if not len(samples):
            raise ValueError(f"Empty audio file: {path}")
        waveform = torch.from_numpy(samples).mean(dim=1)
        if rate != metric.sample_rate:
            waveform = resample(waveform, rate, metric.sample_rate)
        score = metric(waveform[None], torch.tensor([waveform.numel()]))
        scores.append((path.stem, score))

    output = Path(config.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("utterance_id", "utmos"))
        writer.writerows(scores)
    print(
        f"Mean {type(metric).__name__} ({len(scores)} files): {mean(score for _, score in scores):.4f}"
    )
    print(output)


if __name__ == "__main__":
    main()
