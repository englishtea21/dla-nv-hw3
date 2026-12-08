def unpadded_waveforms(waveform_lengths, *waveforms):
    """Yield the aligned mono signals for each utterance in the batch."""
    if waveform_lengths.ndim != 1 or waveform_lengths.numel() == 0:
        raise ValueError("waveform_lengths must contain one length per utterance")

    mono_batches = [
        waveform.squeeze(1) if waveform.ndim == 3 else waveform
        for waveform in waveforms
    ]

    max_length = min(batch.size(-1) for batch in mono_batches)
    for index, length in enumerate(waveform_lengths.tolist()):
        if not isinstance(length, int) or not 0 < length <= max_length:
            raise ValueError("waveform_lengths must not be empty or above max length")
        yield tuple(batch[index, :length] for batch in mono_batches)
