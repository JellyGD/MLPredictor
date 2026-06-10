# 卡顿概率模型 CoreML 接入文档

## 1. 模型训练与产物路径

当前推荐接入版本为 Puffer 真实样本 + LIVE-Netflix 合成卡顿辅助样本训练出的 10 秒采样模型。

训练数据：

```text
/Users/jelly/Documents/predictor/data/processed/puffer_plus_live_netflix_10s_seq6_samples.csv
```

LIVE-Netflix 辅助数据：

```text
/Users/jelly/Documents/predictor/data/processed/live_netflix_synthetic_10s_seq6_samples.csv
```

训练输出目录：

```text
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch
```

核心产物：

```text
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/model.pt
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/model.onnx
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlpackage
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlmodelc
/Users/jelly/Documents/predictor/outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/thresholds.csv
```

Objective-C Demo 当前已接入的模型资源：

```text
/Users/jelly/Documents/predictor/ios/StallPredictorObjCApp/Resources/StallPredictor.mlmodelc
```

训练命令：

```bash
.venv312/bin/python scripts/train.py \
  --samples data/processed/puffer_plus_live_netflix_10s_seq6_samples.csv \
  --output-dir outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch \
  --epochs 30
```

CoreML 导出命令：

```bash
.venv312/bin/python scripts/export_coreml.py \
  --checkpoint outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/model.pt \
  --output outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlpackage
```

编译 `.mlmodelc`：

```bash
xcrun coremlcompiler compile \
  outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch/StallPredictor.mlpackage \
  outputs/stall_lstm_10s_seq6_puffer_plus_live_netflix_30epoch
```

模型训练指标：

```text
参数量：51265
输入维度：4
序列长度：6
默认训练阈值：0.7
验证 accuracy：0.5357
验证 precision：0.1493
验证 recall：1.0000
验证 f1：0.2599
```

阈值扫描建议：

```text
推荐业务阈值：0.95
threshold：0.95
accuracy：0.9689
precision：0.7989
recall：0.8274
f1：0.8129
```

## 2. CoreML 输入输出

模型输入名：

```text
features
```

输入类型：

```text
MLMultiArray Float32
shape = [1, 6, 4]
```

含义：

```text
1：batch size，端侧固定传 1
6：最近 6 个采样点
4：每个采样点 4 个特征
```

当前网卡/播放器数据 10 秒读取一次，所以 6 个采样点约覆盖最近 60 秒。

每个采样点的 4 个特征顺序必须固定：

```text
0. bw_mean_10s    最近 10 秒平均带宽，单位建议使用 bytes/s
1. bw_var_10s     最近 10 秒带宽方差
2. buffer_now     当前播放缓存，单位建议使用秒
3. video_bitrate  当前视频码率，单位建议使用 bits/s
```

启动阶段不足 6 个采样点时，使用第一个有效采样点在前面补齐。例如只有 3 个点：

```text
[s1, s2, s3] -> [s1, s1, s1, s1, s2, s3]
```

模型输出名：

```text
stall_probability
```

输出类型：

```text
MLMultiArray Float32
shape = [1]
```

输出含义：

```text
0.0 表示低卡顿风险
1.0 表示高卡顿风险
```

端侧建议读取 `stall_probability[0]` 作为卡顿概率。

## 3. Objective-C CoreML 接入逻辑

外部 App 接入时，需要把编译后的 `StallPredictor.mlmodelc` 加入 App Bundle。

加载模型：

```objc
NSURL *modelURL = [[NSBundle mainBundle] URLForResource:@"StallPredictor" withExtension:@"mlmodelc"];
MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
configuration.computeUnits = MLComputeUnitsCPUOnly;
MLModel *model = [MLModel modelWithContentsOfURL:modelURL configuration:configuration error:&error];
```

构造输入：

```objc
MLMultiArray *array = [[MLMultiArray alloc] initWithShape:@[@1, @6, @4]
                                                 dataType:MLMultiArrayDataTypeFloat32
                                                    error:&error];

NSInteger offset = 0;
for (NSArray<NSNumber *> *sample in paddedSamples) {
    for (NSNumber *value in sample) {
        array[offset] = value;
        offset += 1;
    }
}

MLFeatureValue *features = [MLFeatureValue featureValueWithMultiArray:array];
MLDictionaryFeatureProvider *provider =
    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"features": features}
                                                      error:&error];
```

执行推理：

```objc
id<MLFeatureProvider> output = [model predictionFromFeatures:provider error:&error];
MLFeatureValue *value = [output featureValueForName:@"stall_probability"];
double probability = value.multiArrayValue[0].doubleValue;
```

当前 OC 示例封装位置：

```text
/Users/jelly/Documents/predictor/ios/StallPredictorObjCApp/Sources/StallPredictorRunner.h
/Users/jelly/Documents/predictor/ios/StallPredictorObjCApp/Sources/StallPredictorRunner.m
```

推荐外部 App 直接复用 `predictProbabilityWithSamples:error:` 这一层 API：

```objc
- (double)predictProbabilityWithSamples:(NSArray<NSArray<NSNumber *> *> *)samples
                                  error:(NSError **)error;
```

调用方只需要传入 1 到 6 个采样点，每个采样点 4 个值。内部会自动补齐到 `[1, 6, 4]`。

## 4. 性能数据

以下为当前 OC Demo 侧实测数据：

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

解释：

```text
平均推理耗时约 0.0013ms，远低于 10 秒采样周期。
RSS 增量约 0.45MB，端侧内存开销很小。
推理前后瞬时 CPU 使用率均为 20.10%，没有明显抬升。
推理期间平均 CPU 使用率 5152.90% 是由极短 wall time 下的 CPU time / wall time 计算放大导致，适合作为压测参考，不建议单独作为线上 CPU 指标。
```

线上建议：

```text
每 10 秒推理一次。
模型加载后常驻复用，不要每次推理重新加载模型。
输入 MLMultiArray 可按需复用，减少频繁分配。
推理放在非 UI 主线程。
```

## 5. 概率到缓存帧数的端侧策略

模型只输出卡顿概率，不直接修改播放器缓存。端侧需要把概率映射到目标缓存策略。

推荐初始策略：

```text
probability < 0.50
  风险等级：低
  目标缓存：保持当前策略，例如 3s
  行为：不额外拉高缓存，正常 ABR

0.50 <= probability < 0.80
  风险等级：中
  目标缓存：提高到 4s
  行为：适度保守，避免激进升码率

0.80 <= probability < 0.95
  风险等级：高
  目标缓存：提高到 5s
  行为：限制升码率，优先补缓存

probability >= 0.95
  风险等级：极高
  目标缓存：提高到 6s 或业务允许的安全缓存上限
  行为：降档或冻结升档，优先恢复播放稳定性
```

如果播放器内部使用“缓存帧数”而不是“缓存秒数”，按帧率转换：

```text
targetBufferFrames = targetBufferSeconds * videoFPS
```

示例：

```text
24fps：
3s -> 72 帧
4s -> 96 帧
5s -> 120 帧
6s -> 144 帧

30fps：
3s -> 90 帧
4s -> 120 帧
5s -> 150 帧
6s -> 180 帧
```

为避免目标缓存频繁抖动，建议增加迟滞：

```text
升缓存：连续 1 次 probability >= 阈值即可升
降缓存：连续 3 次 probability < 0.50 后再降
冷却时间：至少 30 秒
```

推荐伪代码：

```objc
double probability = [runner predictProbabilityWithSamples:samples error:&error];
double targetBufferSeconds = 3.0;

if (probability >= 0.95) {
    targetBufferSeconds = 6.0;
} else if (probability >= 0.80) {
    targetBufferSeconds = 5.0;
} else if (probability >= 0.50) {
    targetBufferSeconds = 4.0;
}

NSInteger targetBufferFrames = (NSInteger)ceil(targetBufferSeconds * videoFPS);
```

## 6. 接入注意事项

1. 输入单位必须和训练保持一致：带宽使用 bytes/s，码率使用 bits/s，缓存使用秒。
2. 特征顺序不能调整。
3. 每次推理传最近 6 个采样点，最新采样点放在最后。
4. 概率阈值建议先使用 `0.95` 做高风险阈值，再结合线上误报率调整。
5. LIVE-Netflix 数据是合成辅助正例，不能代表真实网络分布；后续仍应继续补真实播放器卡顿日志。
