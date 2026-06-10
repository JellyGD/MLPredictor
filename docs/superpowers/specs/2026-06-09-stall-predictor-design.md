# Stall Predictor Design

## Goal

Build a lightweight training pipeline for predicting whether video playback will stall in the next 3 seconds. The first version uses Puffer as the primary supervised dataset and keeps LIVE-Netflix as an optional auxiliary dataset because it is more QoE-pattern oriented than session-log oriented.

## Data Scope

Puffer provides the first-class training signal:

- `video_sent_*.csv` supplies chunk send events, estimated delivery rate, current buffer, cumulative rebuffer time, chunk size, and format.
- `client_buffer_*.csv` supplies client playback events including `rebuffer`, `play`, periodic timer events, buffer, and cumulative rebuffer time.
- Streams are grouped by `(session_id, index)`.

LIVE-Netflix is not mixed into the first baseline training set. It can be imported later for QoE sensitivity checks or synthetic rebuffer-pattern validation.

## Feature Definition

Each sample is anchored at a playback event timestamp.

- `bw_mean_10s`: mean throughput in bytes per second over the previous 10 seconds.
- `bw_var_10s`: throughput variance over the previous 10 seconds.
- `buffer_now`: current playback buffer in seconds.
- `video_bitrate`: current chunk bitrate in bits per second, computed from chunk size and Puffer's 2.002 second chunk duration.

## Label Definition

`stall_next_3s` is `1` when either condition is true in the next 3 seconds for the same stream:

- A `client_buffer` event is `rebuffer`.
- `cum_rebuf` increases.

Otherwise the label is `0`.

## Model

The baseline model is a 2-layer LSTM followed by one fully connected classifier. Input shape is `(batch, sequence, 4)`, with a default sequence length of 6 for 10-second network sampling. Default hidden size is 64, which keeps the model well below 500k parameters.

## Training

Use binary classification with `BCEWithLogitsLoss` and Adam. Split by session rather than by row to avoid leakage. Report accuracy, precision, recall, and F1 at threshold 0.7.

## Export

The training script exports ONNX. iOS conversion should target Core ML `.mlmodel` or `.mlpackage`; Android conversion can target `.tflite`.

## Player Integration

Runtime logic collects the same four features every 10 seconds over a 6-sample rolling window. During startup, pad the front of the sequence with the first valid sample until 6 samples are available. When predicted stall probability exceeds `0.70`, increase the target buffer threshold from 3 seconds to 5 seconds. Add hysteresis before lowering the threshold to avoid oscillation.
