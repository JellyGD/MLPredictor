# iOS Player Stall Predictor

This project prepares Puffer streaming logs, trains a lightweight LSTM stall predictor, and exports ONNX for later Core ML / TensorFlow Lite conversion.

## Dataset Layout

Put downloaded Puffer CSV files under `data/raw/puffer/`:

```text
data/raw/puffer/
  video_sent_YYYY.csv
  client_buffer_YYYY.csv
```

LIVE-Netflix is intentionally not mixed into the first baseline because it is a QoE database with distorted videos, MOS, metadata, and rebuffer/compression patterns rather than real session telemetry. It can be converted into synthetic auxiliary samples to test and train stall-sensitive behavior when Puffer samples do not contain enough positive rebuffer examples.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install ".[dev,train]"
```

## Prepare Samples

```bash
python scripts/prepare_puffer.py \
  --video-sent data/raw/puffer/video_sent.csv \
  --client-buffer data/raw/puffer/client_buffer.csv \
  --output data/processed/puffer_samples.csv
```

Optional LIVE-Netflix auxiliary conversion:

```bash
python scripts/prepare_live_netflix.py \
  --root live_netflix_database \
  --output data/processed/live_netflix_synthetic_10s_seq6_samples.csv
```

The LIVE-Netflix converter labels `stall_next_3s` from future rebuffer frames and synthesizes the four deployable features. Keep these rows marked with `source=live_netflix_synthetic`; they are useful for stall-shape learning, not a replacement for real network telemetry.

## Train

```bash
python scripts/train.py \
  --samples data/processed/puffer_samples.csv \
  --output-dir outputs/stall_lstm \
  --epochs 30
```

Current deployable feature columns:

- `bw_mean_10s`
- `bw_var_10s`
- `buffer_now`
- `video_bitrate`

The mobile model uses 6 time steps. With one network sample every 10 seconds,
the Core ML input shape is `[1, 6, 4]`, covering roughly the latest 60 seconds.
If fewer than 6 samples are available during startup, pad the front of the
sequence with the first valid sample and keep the newest real sample at the end.

## Export ONNX

```bash
python scripts/export_onnx.py \
  --checkpoint outputs/stall_lstm/model.pt \
  --output outputs/stall_lstm/model.onnx
```

For iOS, convert ONNX to Core ML `.mlmodel` or `.mlpackage`. For Android, convert the trained model path to `.tflite` using your mobile inference toolchain.

## Scan Decision Thresholds

Do not hard-code `0.70` before checking validation behavior. Run a threshold scan after training:

```bash
python scripts/evaluate_thresholds.py \
  --samples data/processed/puffer_2026-05-23_to_2026-05-26_50mb_samples.csv \
  --checkpoint outputs/stall_lstm_4day_50mb_resume10/model.pt \
  --output outputs/stall_lstm_4day_50mb_resume10/threshold_scan.csv
```

For the previous 4-day Puffer prefix model, the best F1 threshold was around `0.98`:

```text
threshold  accuracy  precision  recall   f1
0.9800     0.9601    0.4827     0.4529   0.4673
```

Player integration should treat this as a tunable policy threshold. A conservative first rule is: raise the target buffer from 3 seconds to 5 seconds when `stall_probability >= 0.98`, then only lower it after the stream remains stable for a cooldown window.

The current 10-second sampling interface uses these generated sample artifacts:

```text
outputs/stall_lstm_10s_seq6_sample_5epoch/model.pt
outputs/stall_lstm_10s_seq6_sample_5epoch/model.onnx
outputs/stall_lstm_10s_seq6_sample_5epoch/StallPredictor.mlmodelc
```

The LIVE-Netflix auxiliary retrain uses:

```text
data/processed/puffer_plus_live_netflix_10s_seq6_samples.csv
outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/model.pt
outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/model.onnx
outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlmodelc
```

An ablation with `rtt_mean_10s`, `buffer_delta_10s`, and `bw_to_bitrate_ratio_10s` did not improve validation F1 on the current split, so the deployable checkpoint still uses the original four features.
