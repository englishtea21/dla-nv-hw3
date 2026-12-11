import csv
import math
from pathlib import Path
from statistics import mean

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate
from pystoi import stoi
from torchaudio.functional import resample


def read_mono(path, sample_rate):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError(f"Empty audio file: {path}")
    waveform = torch.from_numpy(samples).mean(dim=1)
    if rate != sample_rate:
        waveform = resample(waveform, rate, sample_rate)
    return waveform[None]


@hydra.main(
    version_base=None, config_path="src/configs", config_name="evaluate_neural_mos"
)
def main(config):
    paths = sorted(Path(config.input_dir).glob("*.wav"))
    if not paths:
        raise ValueError(f"No WAV files in {config.input_dir}")

    mos = instantiate(config.mos)
    sample_rate = mos.sample_rate
    mos_name = type(mos).__name__
    columns = [mos_name]
    if config.reference_dir:
        pesq = instantiate(config.pesq)
        columns.extend([f"{mos_name}_reference", "pesq", "stoi"])

    scores = []
    for path in paths:
        generated = read_mono(path, sample_rate)
        length = torch.tensor([generated.size(1)])
        row = [path.stem, mos(generated, length)]
        if config.reference_dir:
            reference_path = Path(config.reference_dir) / path.name
            if not reference_path.is_file():
                raise FileNotFoundError(
                    f"Missing reference for {path.name}: {reference_path}"
                )
            reference = read_mono(reference_path, sample_rate)
            reference_mos = mos(reference, torch.tensor([reference.size(1)]))
            n = min(reference.size(1), generated.size(1))
            reference = reference[:, :n]
            generated = generated[:, :n]
            pesq_score = pesq(reference, generated, torch.tensor([n]))
            stoi_score = stoi(reference[0].numpy(), generated[0].numpy(), sample_rate)
            if not (math.isfinite(pesq_score) and math.isfinite(stoi_score)):
                raise ValueError(f"Undefined PESQ or STOI for {path.name}")
            row.extend([reference_mos, pesq_score, stoi_score])
        scores.append(row)

    output = Path(config.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["utterance_id", *columns])
        writer.writerows(scores)
    for index, name in enumerate(columns, start=1):
        average = mean(row[index] for row in scores)
        print(f"Mean {name} ({len(scores)} files): {average:.4f}")
    print(output)


if __name__ == "__main__":
    main()
