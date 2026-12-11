# HiFi-GAN vocoder

A HiFi-GAN vocoder trained on LJSpeech. For text-to-speech, Tacotron 2 converts English text to a mel spectrogram and HiFi-GAN generates the waveform.

## Colab demo

Open [the demo in Colab](https://colab.research.google.com/github/englishtea21/dla-nv-hw3/blob/testing-preparation/Demo.ipynb), paste a public Yandex Disk link to the dataset ZIP, and run all cells. Leave the link empty to use the sample transcriptions. The notebook generates WAV files, reports UTMOS scores, and lets you listen to a typed prompt. For private resources, grant the notebook access to the matching Colab secrets (`GITHUB_TOKEN` and/or `HF_TOKEN`).

## Local installation

From the repository root, install the locked Python 3.12 environment with uv. Dependencies are defined in `pyproject.toml` and pinned in `uv.lock`. [requirements.txt](requirements.txt) lists the direct dependencies.

```sh
python -m pip install uv
uv sync --locked --no-dev --python 3.12
```

## Synthesis

Download the vocoder checkpoint used in the demo. If the checkpoint is private, set `HF_TOKEN` to a Hugging Face token with read access. Tacotron 2 downloads on first use.

```sh
uv run --no-sync hf download kdemyokhin/dla-nv-hw3 checkpoint-best/checkpoint.pth \
  --revision e37dd6eaccafd1da332efcad6aaf5a8e5323682c --local-dir checkpoints
```

For a single prompt, the output is `output/prompt/prompt.wav`.

```sh
uv run --no-sync python synthesize.py checkpoint=checkpoints/checkpoint-best/checkpoint.pth \
  'text="The concert begins at seven."' output_dir=output/prompt
```

For a dataset, put one UTF-8 text file per utterance in `data/test/transcriptions/`. Each `<id>.txt` produces `output/dataset/<id>.wav`.

```sh
uv run --no-sync python synthesize.py checkpoint=checkpoints/checkpoint-best/checkpoint.pth \
  dataset_dir=data/test output_dir=output/dataset
uv run --no-sync python evaluate_neural_mos.py input_dir=output/dataset
```

## Reproduce the final model

To reproduce the final `classic_gan_middle_ds_strong_ms_stft` run, use [src/configs/classic_gan_middle_ds_strong_ms_stft.yaml](src/configs/classic_gan_middle_ds_strong_ms_stft.yaml). The trained checkpoint is in the [Hugging Face repository at revision `e37dd6eaccafd1da332efcad6aaf5a8e5323682c`](https://huggingface.co/kdemyokhin/dla-nv-hw3/tree/e37dd6eaccafd1da332efcad6aaf5a8e5323682c).

Set your Comet credentials, Hugging Face write token and destination repository in `.env` using [.env.example](.env.example). From the repository root, run the following command with the path to your extracted LJSpeech dataset.

```sh
uv run --env-file .env python train.py --config-name classic_gan_middle_ds_strong_ms_stft \
  model=hifi_gan_classic_g_middle_ds \
  writer.run_name=classic_gan_middle_ds_strong_ms_stft \
  data.data_dir=/path/to/LJSpeech-1.1
```

## Training logs

The [Comet runs](https://www.comet.com/liskirill37/dla-hw3-hifi-gan/) contain the loss curves, validation metrics and audio samples.
