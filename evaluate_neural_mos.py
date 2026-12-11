import csv
from pathlib import Path
from statistics import mean

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate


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
        waveform, rate = sf.read(path, dtype="float32")
        if rate != metric.sample_rate or waveform.ndim != 1 or waveform.size == 0:
            raise ValueError(
                f"Expected non-empty mono audio at {metric.sample_rate} Hz: {path}"
            )
        score = metric(torch.from_numpy(waveform)[None], torch.tensor([waveform.size]))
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
