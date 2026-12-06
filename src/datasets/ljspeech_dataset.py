from fcntl import LOCK_EX, flock
from math import log
from pathlib import Path
from random import Random

import numpy as np
import soundfile as sf
import torch
from torch.nn.functional import pad
from torch.utils.data import Dataset
from tqdm import tqdm


class LJSpeechDataset(Dataset):
    """Read an extracted LJSpeech split and prepare aligned vocoder examples."""

    def __init__(
        self,
        data_dir,
        split,
        val_size,
        split_seed,
        mel_transform,
        segment_size=None,
        mel_cache="off",
        limit=None,
        random_crop=True,
    ):
        self.data_dir = Path(data_dir)
        self.mel_transform = mel_transform
        self.random_crop = random_crop
        self.segment_size = segment_size
        self.hop_length = mel_transform.hop_length
        self.mel_pad_value = log(mel_transform.log_floor)
        # for centered STFT with reflection padding
        self.min_samples = (
            mel_transform.n_fft // 2 // self.hop_length + 1
        ) * self.hop_length
        if segment_size is not None and (
            segment_size < self.min_samples or segment_size % self.hop_length
        ):
            raise ValueError(
                f"segment_size must be a multiple of {self.hop_length} "
                f"and at least {self.min_samples} samples"
            )
        if split not in ("train", "val"):
            raise ValueError(f"Unknown LJSpeech split: {split!r}")
        if mel_cache not in ("off", "lazy", "precompute"):
            raise ValueError("mel_cache must be off, lazy, or precompute")

        transcripts = self._read_transcripts()
        if not 0 < val_size < len(transcripts):
            raise ValueError("val_size must leave at least one utterance in each split")

        utterance_ids = sorted(transcripts)
        Random(split_seed).shuffle(utterance_ids)
        selected_ids = (
            utterance_ids[:val_size] if split == "val" else utterance_ids[val_size:]
        )
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        self.utterance_ids = sorted(selected_ids)[:limit]
        self.transcripts = transcripts
        self.cache_dir = self._make_cache_dir() if mel_cache != "off" else None
        if mel_cache == "precompute":
            self.precompute_mels()

    def _read_transcripts(self):
        metadata_path = self.data_dir / "metadata.csv"
        transcripts = {}
        with metadata_path.open(encoding="utf-8") as metadata:
            for line_number, line in enumerate(metadata, start=1):
                fields = line.rstrip("\r\n").split("|")
                if len(fields) != 3 or not fields[0]:
                    raise ValueError(f"Invalid record in {metadata_path}:{line_number}")
                utterance_id, text, normalized_text = fields
                if utterance_id in transcripts:
                    raise ValueError(f"Duplicate LJSpeech utterance ID: {utterance_id}")
                transcripts[utterance_id] = normalized_text
        return transcripts

    def __len__(self):
        return len(self.utterance_ids)

    def __getitem__(self, index):
        utterance_id = self.utterance_ids[index]
        waveform, mel = self._load_record(utterance_id)
        waveform, mel, valid_samples = self._prepare_sample(waveform, mel)
        return {
            "utterance_id": utterance_id,
            "text": self.transcripts[utterance_id],
            "waveform": waveform,
            "waveform_length": valid_samples,
            "mel": mel,
        }

    def precompute_mels(self):
        """Enable the cache and compute full mel spectrograms for this split."""
        if self.cache_dir is None:
            self.cache_dir = self._make_cache_dir()
        for utterance_id in tqdm(self.utterance_ids, desc="Caching LJSpeech mels"):
            if not (self.cache_dir / f"{utterance_id}.npy").is_file():
                self._load_record(utterance_id)

    def _make_cache_dir(self):
        cache_dir = self.data_dir / "mel_cache" / "v2" / self.mel_transform.cache_key
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _load_record(self, utterance_id):
        audio_path = self.data_dir / "wavs" / f"{utterance_id}.wav"
        waveform = self._read_waveform(audio_path)
        if self.cache_dir is None:
            return waveform, self._compute_mel(waveform)

        cache_path = self.cache_dir / f"{utterance_id}.npy"
        with cache_path.open("a+b") as cache_file:
            # concurrent workers can reuse a finished write
            flock(cache_file, LOCK_EX)
            cache_file.seek(0)
            try:
                mel = torch.from_numpy(np.load(cache_file, allow_pickle=False))
            except (EOFError, ValueError):
                mel = self._compute_mel(waveform)
                cache_file.seek(0)
                cache_file.truncate()
                np.save(cache_file, mel.numpy(), allow_pickle=False)
        return waveform, mel

    def _read_waveform(self, audio_path):
        audio, sample_rate = sf.read(audio_path, dtype="float32")
        if (
            sample_rate != self.mel_transform.sample_rate
            or audio.ndim != 1
            or audio.size == 0
        ):
            raise ValueError(
                f"{audio_path} must contain non-empty mono audio "
                f"at {self.mel_transform.sample_rate} Hz"
            )
        return torch.from_numpy(audio).unsqueeze(0)

    @torch.no_grad()
    def _compute_mel(self, waveform):
        mel_input = waveform
        # fix for short segments
        if waveform.size(-1) <= self.mel_transform.n_fft // 2:
            mel_input = pad(waveform, (0, self.min_samples - waveform.size(-1)))
        return self.mel_transform(mel_input)[0]

    def _prepare_sample(self, waveform, mel):
        num_samples = waveform.size(-1)
        full_frames = (
            max(self.min_samples, num_samples + self.hop_length - 1) // self.hop_length
        )
        target_size = self.segment_size or full_frames * self.hop_length
        target_frames = target_size // self.hop_length

        last_start = (num_samples - target_size) // self.hop_length
        start_frame = (
            torch.randint(last_start + 1, ()).item()
            if self.random_crop and last_start > 0
            else 0
        )
        start_sample = start_frame * self.hop_length
        waveform = waveform[..., start_sample : start_sample + target_size]
        end_frame = min(full_frames, start_frame + target_frames)
        mel = mel[..., start_frame:end_frame]

        valid_samples = waveform.size(-1)
        waveform = pad(waveform, (0, target_size - valid_samples))
        mel = pad(mel, (0, target_frames - mel.size(-1)), value=self.mel_pad_value)
        return waveform, mel, valid_samples
