#!/usr/bin/env bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

run() {
    local config="$1"
    shift
    printf '\n=== Training with %s | %s ===\n' "$config" "$*"
    uv run --env-file .env python train.py --config-name "$config" "$@"
}

# run hifi_gan_baseline model=hifi_gan_classic writer.run_name=classic_gan
# run hifi_gan_ms_stft_loss model=hifi_gan_classic writer.run_name=classic_gan_ms_stft_loss
# run hifi_gan_baseline model=hifi_gan_classic_g_middle_ds writer.run_name=classic_g_middle_ds
# run hifi_gan_baseline model=hifi_gan_middle_ds_lite writer.run_name=middle_g_lite_ds
# run classic_gan_middle_ds_strong_ms_stft model=hifi_gan_classic_g_middle_ds writer.run_name=classic_gan_middle_ds_strong_ms_stft
# run classic_g_middle_ds_strong_ms_stft_small_sz model=hifi_gan_classic_g_middle_ds writer.run_name=classic_g_middle_ds_strong_ms_stft_small_sz
run classic_gan_middle_ds_strong_various_ms_stft_bigger_sz model=hifi_gan_classic_g_middle_ds writer.run_name=classic_gan_middle_ds_strong_various_ms_stft_bigger_sz
run classic_gan_middle_ds_strong_ms_stft_bigger_sz model=hifi_gan_classic_g_middle_ds writer.run_name=classic_gan_middle_ds_strong_ms_stft_bigger_sz
