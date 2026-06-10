# 外部 App 卡顿概率模型对接文档

## 1. 对接目标

外部 App 接入 `StallPredictor.mlmodelc` 后，每 10 秒收集一次播放器和网络状态，调用 CoreML 模型输出 `stall_probability`，再根据概率调整目标缓存帧数或缓存秒数。

模型职责：

```text
输入最近 6 个采样点的网络/播放特征
输出未来短时间内的卡顿风险概率
```

播放器职责：

```text
收集特征
调用模型
根据概率调整缓存策略和码率策略
记录线上效果
```

## 2. 交付文件

模型文件：

```text
StallPredictor.mlmodelc
```

当前文件位置：

```text
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlmodelc
```

Objective-C 示例：

```text
/Users/jelly/Documents/predictor/ios/StallPredictorObjCApp
```

核心示例类：

```text
/Users/jelly/Documents/predictor/ios/StallPredictorObjCApp/Sources/StallPredictorRunner.h
/Users/jelly/Documents/predictor/ios/StallPredictorObjCApp/Sources/StallPredictorRunner.m
```

训练和导出产物：

```text
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/model.pt
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/model.onnx
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlpackage
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlmodelc
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/thresholds.csv
```

## 3. App 侧需要提供的数据

每 10 秒提供一个采样点，每个采样点包含 4 个字段：

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `bw_mean_10s` | Float32 | bytes/s | 最近 10 秒平均下载带宽 |
| `bw_var_10s` | Float32 | bytes/s 的方差 | 最近 10 秒带宽波动 |
| `buffer_now` | Float32 | 秒 | 当前播放器可播放缓存 |
| `video_bitrate` | Float32 | bits/s | 当前播放视频码率 |

模型每次需要最近 6 个采样点：

```text
[
  [bw_mean_10s, bw_var_10s, buffer_now, video_bitrate],
  [bw_mean_10s, bw_var_10s, buffer_now, video_bitrate],
  [bw_mean_10s, bw_var_10s, buffer_now, video_bitrate],
  [bw_mean_10s, bw_var_10s, buffer_now, video_bitrate],
  [bw_mean_10s, bw_var_10s, buffer_now, video_bitrate],
  [bw_mean_10s, bw_var_10s, buffer_now, video_bitrate]
]
```

启动阶段不足 6 个点时：

```text
1 个点：[s1] -> [s1, s1, s1, s1, s1, s1]
2 个点：[s1, s2] -> [s1, s1, s1, s1, s1, s2]
3 个点：[s1, s2, s3] -> [s1, s1, s1, s1, s2, s3]
```

## 4. CoreML 调用流程

1. App 启动或播放器初始化时加载模型。
2. 每 10 秒收集一次网络和播放状态。
3. 将最近 1 到 6 个采样点补齐成 6 个采样点。
4. 构造 `MLMultiArray`，shape 为 `[1, 6, 4]`。
5. 使用输入名 `features` 执行 CoreML 推理。
6. 读取输出名 `stall_probability`。
7. 根据概率调整目标缓存和码率策略。

推荐 Objective-C 接口：

```objc
NSArray<NSArray<NSNumber *> *> *samples = @[
    @[@(12000000.0), @(100000000000.0), @(15.0), @(3000000.0)],
    @[@(11800000.0), @(110000000000.0), @(14.5), @(3000000.0)],
    @[@(9000000.0), @(500000000000.0), @(12.0), @(3000000.0)],
    @[@(5000000.0), @(3000000000000.0), @(8.0), @(3000000.0)],
    @[@(800000.0), @(30000000000000.0), @(2.0), @(3000000.0)],
    @[@(250000.0), @(60000000000000.0), @(0.5), @(3000000.0)]
];

NSError *error = nil;
double probability = [runner predictProbabilityWithSamples:samples error:&error];
```

## 5. 性能验收数据

当前实测：

```text
推理次数：1000
预热次数：0
总耗时（毫秒）：1.2987
平均单次耗时（毫秒）：0.0013
推理前 CPU 使用率（%）：20.10
推理后 CPU 使用率（%）：20.10
推理期间平均 CPU 使用率（%）：5152.90
推理前内存 RSS（MB）：53.9219
推理后内存 RSS（MB）：54.3750
内存变化 RSS（MB）：0.4531
```

外部 App 验收建议：

```text
单次平均耗时：建议小于 5ms
RSS 增量：建议小于 5MB
推理频率：10 秒一次
预热次数：0
推理线程：非 UI 主线程
模型加载：只加载一次，复用 MLModel
```

CPU 说明：

```text
由于 1000 次推理总耗时只有 1.2987ms，推理期间平均 CPU 使用率会被极短时间窗口放大。
更建议观察平均单次耗时、RSS 变化、推理前后 CPU 使用率。
```

## 6. 概率与缓存调整协议

建议外部 App 先按以下策略接入：

| 概率范围 | 风险等级 | 目标缓存秒数 | 24fps 缓存帧数 | 30fps 缓存帧数 | 播放器动作 |
| --- | --- | ---: | ---: | ---: | --- |
| `< 0.50` | 低 | 3s | 72 | 90 | 正常播放，正常 ABR |
| `0.50 - 0.80` | 中 | 4s | 96 | 120 | 轻微保守，避免激进升档 |
| `0.80 - 0.95` | 高 | 5s | 120 | 150 | 优先补缓存，限制升档 |
| `>= 0.95` | 极高 | 6s | 144 | 180 | 降档或冻结升档，优先稳定播放 |

推荐使用迟滞规则：

```text
升缓存：当前 probability 达到阈值即可升
降缓存：连续 3 次 probability < 0.50 后再降
冷却窗口：30 秒
```

推荐记录以下线上字段，用于后续复盘和再训练：

```text
timestamp
session_id
bw_mean_10s
bw_var_10s
buffer_now
video_bitrate
stall_probability
target_buffer_seconds
target_buffer_frames
actual_rebuffer_event
actual_rebuffer_duration
selected_bitrate_after_decision
```

## 7. 联调测试用例

稳定网络：

```text
输入：
bw_mean_10s = 12000000
bw_var_10s = 100000000000
buffer_now = 15
video_bitrate = 3000000

期望：
stall_probability 接近 0
缓存策略保持 3s
```

低缓存高风险：

```text
输入：
bw_mean_10s = 250000
bw_var_10s = 60000000000000
buffer_now = 0.5
video_bitrate = 3000000

期望：
stall_probability 接近 1
缓存策略提高到 6s
```

低码率但缓存足：

```text
输入：
bw_mean_10s = 200000
bw_var_10s = 50000000000000
buffer_now = 8
video_bitrate = 250000

期望：
stall_probability 低于高风险场景
缓存策略不应直接进入极高风险
```

带宽接近码率且缓存低：

```text
输入：
bw_mean_10s = 380000
bw_var_10s = 30000000000000
buffer_now = 1
video_bitrate = 3000000

期望：
stall_probability 接近 1
缓存策略提高到 6s
```

当前 PyTorch 验证概率：

```text
稳定：高带宽/高缓存/中码率      0.000003
风险：低带宽/低缓存/高码率      0.999408
低码率但缓存足                  0.000252
带宽接近码率且缓存低            0.999395
```

当前 OC CoreML 验证概率：

```text
稳定网络概率：0.000079
高风险网络概率：0.985312
带宽恶化概率：0.998497
```

## 8. 常见问题

### 概率为什么不是直接等于实际卡顿？

模型输出的是风险概率，不是已经发生的卡顿事件。播放器应把它作为提前调整缓存和码率的信号。

### 为什么建议阈值用 0.95？

当前训练后阈值扫描显示 `0.95` 的 F1 最好，precision 和 recall 更均衡。`0.7` 会抓到更多风险，但误报更多。

### 是否需要预热？

当前接入策略不做预热，预热次数为 0，直接用实时数据推理。

### 外部 App 是否可以每秒调用一次？

可以调用，但当前模型是按 10 秒采样窗口训练的。若每秒调用，需要仍然保持特征含义为最近 10 秒统计，并注意不要把重复数据当成新的 10 秒采样点。

### 后续如何优化？

继续收集真实 App 侧字段和实际 rebuffer 事件，补充真实正例后重新训练。LIVE-Netflix 只作为辅助合成正例，不能替代真实线上日志。
