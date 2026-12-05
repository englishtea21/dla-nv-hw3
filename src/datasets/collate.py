from math import log

import torch
from torch.nn.utils.rnn import pad_sequence


def ljspeech_collate_fn(dataset_items: list[dict], mel_log_floor: float):
    """Batch waveforms [B, 1, T] and log-mels [B, M, F] with right padding."""
    waveforms = [item["waveform"].squeeze(0) for item in dataset_items]
    mels = [item["mel"].transpose(0, 1) for item in dataset_items]
    mel_batch = pad_sequence(mels, batch_first=True, padding_value=log(mel_log_floor))
    return {
        "waveform": pad_sequence(waveforms, batch_first=True).unsqueeze(1),
        "waveform_lengths": torch.tensor(
            [item["waveform_length"] for item in dataset_items]
        ),
        "mel": mel_batch.transpose(1, 2).contiguous(),
        "mel_lengths": torch.tensor([mel.size(0) for mel in mels]),
        "utterance_id": [item["utterance_id"] for item in dataset_items],
        "text": [item["text"] for item in dataset_items],
    }
