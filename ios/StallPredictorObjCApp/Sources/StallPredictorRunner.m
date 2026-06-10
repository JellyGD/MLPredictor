#import "StallPredictorRunner.h"

#import <CoreML/CoreML.h>
#import <dispatch/dispatch.h>
#import <mach/mach.h>
#import <sys/resource.h>

static NSString *const StallPredictorErrorDomain = @"StallPredictorObjCApp";

@implementation StallPredictorRunResult

- (instancetype)initWithIterations:(NSInteger)iterations
                  warmupIterations:(NSInteger)warmupIterations
                    wallTimeMsTotal:(double)wallTimeMsTotal
                  wallTimeMsAverage:(double)wallTimeMsAverage
              cpuUsagePercentBefore:(double)cpuUsagePercentBefore
               cpuUsagePercentAfter:(double)cpuUsagePercentAfter
             cpuUsagePercentAverage:(double)cpuUsagePercentAverage
          residentMemoryBytesBefore:(uint64_t)residentMemoryBytesBefore
           residentMemoryBytesAfter:(uint64_t)residentMemoryBytesAfter
                    lastProbability:(double)lastProbability {
    self = [super init];
    if (self) {
        _iterations = iterations;
        _warmupIterations = warmupIterations;
        _wallTimeMsTotal = wallTimeMsTotal;
        _wallTimeMsAverage = wallTimeMsAverage;
        _cpuUsagePercentBefore = cpuUsagePercentBefore;
        _cpuUsagePercentAfter = cpuUsagePercentAfter;
        _cpuUsagePercentAverage = cpuUsagePercentAverage;
        _residentMemoryBytesBefore = residentMemoryBytesBefore;
        _residentMemoryBytesAfter = residentMemoryBytesAfter;
        _lastProbability = lastProbability;
    }
    return self;
}

- (NSString *)summary {
    double memoryBeforeMB = (double)self.residentMemoryBytesBefore / 1048576.0;
    double memoryAfterMB = (double)self.residentMemoryBytesAfter / 1048576.0;
    double memoryDeltaMB = ((double)((int64_t)self.residentMemoryBytesAfter - (int64_t)self.residentMemoryBytesBefore)) / 1048576.0;

    return [NSString stringWithFormat:
            @"推理次数：%ld\n"
            "预热次数：%ld\n"
            "总耗时（毫秒）：%.4f\n"
            "平均单次耗时（毫秒）：%.4f\n"
            "推理前 CPU 使用率（%%）：%.2f\n"
            "推理后 CPU 使用率（%%）：%.2f\n"
            "推理期间平均 CPU 使用率（%%）：%.2f\n"
            "推理前内存 RSS（MB）：%.4f\n"
            "推理后内存 RSS（MB）：%.4f\n"
            "内存变化 RSS（MB）：%.4f\n"
            "最后一次卡顿概率：%.6f",
            (long)self.iterations,
            (long)self.warmupIterations,
            self.wallTimeMsTotal,
            self.wallTimeMsAverage,
            self.cpuUsagePercentBefore,
            self.cpuUsagePercentAfter,
            self.cpuUsagePercentAverage,
            memoryBeforeMB,
            memoryAfterMB,
            memoryDeltaMB,
            self.lastProbability];
}

@end

@interface StallPredictorRunner ()

@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) id<MLFeatureProvider> featureProvider;

@end

@implementation StallPredictorRunner

- (instancetype)initWithCompiledModelURL:(NSURL *)compiledModelURL error:(NSError **)error {
    self = [super init];
    if (self) {
        MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
        configuration.computeUnits = MLComputeUnitsCPUOnly;
        _model = [MLModel modelWithContentsOfURL:compiledModelURL configuration:configuration error:error];
        if (!_model) {
            return nil;
        }
        _featureProvider = [StallPredictorRunner makeInputProviderWithError:error];
        if (!_featureProvider) {
            return nil;
        }
    }
    return self;
}

- (StallPredictorRunResult *)runWithIterations:(NSInteger)iterations
                              warmupIterations:(NSInteger)warmupIterations
                                         error:(NSError **)error {
    if (iterations <= 0) {
        if (error) {
            *error = [NSError errorWithDomain:StallPredictorErrorDomain
                                         code:1
                                     userInfo:@{NSLocalizedDescriptionKey: @"iterations 必须大于 0。"}];
        }
        return nil;
    }

    double lastProbability = 0.0;
    for (NSInteger index = 0; index < warmupIterations; index += 1) {
        if (![self predictProbability:&lastProbability error:error]) {
            return nil;
        }
    }

    uint64_t rssBefore = [StallPredictorRunner residentMemoryBytes];
    double cpuUsageBefore = [StallPredictorRunner processCPUUsagePercent];
    double cpuBefore = [StallPredictorRunner cpuTimeSeconds];
    uint64_t wallBefore = dispatch_time(DISPATCH_TIME_NOW, 0);

    for (NSInteger index = 0; index < iterations; index += 1) {
        if (![self predictProbability:&lastProbability error:error]) {
            return nil;
        }
    }

    uint64_t wallAfter = dispatch_time(DISPATCH_TIME_NOW, 0);
    double cpuAfter = [StallPredictorRunner cpuTimeSeconds];
    double cpuUsageAfter = [StallPredictorRunner processCPUUsagePercent];
    uint64_t rssAfter = [StallPredictorRunner residentMemoryBytes];
    double wallMsTotal = (double)(wallAfter - wallBefore) / 1000000.0;
    double wallSecondsTotal = wallMsTotal / 1000.0;
    double cpuUsageAverage = wallSecondsTotal > 0.0 ? ((cpuAfter - cpuBefore) / wallSecondsTotal) * 100.0 : 0.0;

    return [[StallPredictorRunResult alloc] initWithIterations:iterations
                                             warmupIterations:warmupIterations
                                               wallTimeMsTotal:wallMsTotal
                                             wallTimeMsAverage:wallMsTotal / (double)iterations
                                         cpuUsagePercentBefore:cpuUsageBefore
                                          cpuUsagePercentAfter:cpuUsageAfter
                                        cpuUsagePercentAverage:cpuUsageAverage
                                     residentMemoryBytesBefore:rssBefore
                                      residentMemoryBytesAfter:rssAfter
                                               lastProbability:lastProbability];
}

- (double)predictProbabilityWithSamples:(NSArray<NSArray<NSNumber *> *> *)samples error:(NSError **)error {
    id<MLFeatureProvider> featureProvider = [StallPredictorRunner makeInputProviderWithSamples:samples error:error];
    if (!featureProvider) {
        return 0.0;
    }

    double probability = 0.0;
    if (![self predictProbability:&probability featureProvider:featureProvider error:error]) {
        return 0.0;
    }
    return probability;
}

- (BOOL)predictProbability:(double *)probability error:(NSError **)error {
    return [self predictProbability:probability featureProvider:self.featureProvider error:error];
}

- (BOOL)predictProbability:(double *)probability
           featureProvider:(id<MLFeatureProvider>)featureProvider
                     error:(NSError **)error {
    id<MLFeatureProvider> output = [self.model predictionFromFeatures:featureProvider error:error];
    if (!output) {
        return NO;
    }

    NSArray<NSString *> *names = @[@"stall_probability", @"stall_logit", @"linear_0", @"var_14"];
    for (NSString *name in names) {
        MLFeatureValue *value = [output featureValueForName:name];
        if (!value) {
            continue;
        }
        if (value.type == MLFeatureTypeMultiArray) {
            *probability = value.multiArrayValue[0].doubleValue;
            return YES;
        }
        if (value.type == MLFeatureTypeDouble) {
            *probability = value.doubleValue;
            return YES;
        }
    }

    if (error) {
        NSString *availableNames = [[[output featureNames] allObjects] componentsJoinedByString:@","];
        *error = [NSError errorWithDomain:StallPredictorErrorDomain
                                     code:2
                                 userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"输出中没有找到 stall_probability。可用输出：%@", availableNames]}];
    }
    return NO;
}

+ (id<MLFeatureProvider>)makeInputProviderWithError:(NSError **)error {
    NSMutableArray<NSArray<NSNumber *> *> *samples = [NSMutableArray array];
    for (NSInteger index = 0; index < 6; index += 1) {
        float step = (float)index / 5.0f;
        [samples addObject:@[
            @(4500000.0f + step * 600000.0f),
            @(1200000000000.0f + step * 100000000000.0f),
            @(3.2f - step * 1.1f),
            @(2800000.0f)
        ]];
    }
    return [self makeInputProviderWithSamples:samples error:error];
}

+ (id<MLFeatureProvider>)makeInputProviderWithSamples:(NSArray<NSArray<NSNumber *> *> *)samples error:(NSError **)error {
    NSArray<NSArray<NSNumber *> *> *paddedSamples = [self paddedSamplesFromSamples:samples error:error];
    if (!paddedSamples) {
        return nil;
    }

    MLMultiArray *array = [[MLMultiArray alloc] initWithShape:@[@1, @6, @4]
                                                     dataType:MLMultiArrayDataTypeFloat32
                                                        error:error];
    if (!array) {
        return nil;
    }

    NSInteger offset = 0;
    for (NSArray<NSNumber *> *sample in paddedSamples) {
        for (NSNumber *value in sample) {
            array[offset] = value;
            offset += 1;
        }
    }

    MLFeatureValue *features = [MLFeatureValue featureValueWithMultiArray:array];
    return [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"features": features} error:error];
}

+ (NSArray<NSArray<NSNumber *> *> *)paddedSamplesFromSamples:(NSArray<NSArray<NSNumber *> *> *)samples error:(NSError **)error {
    if (samples.count == 0 || samples.count > 6) {
        if (error) {
            *error = [NSError errorWithDomain:StallPredictorErrorDomain
                                         code:3
                                     userInfo:@{NSLocalizedDescriptionKey: @"samples 数量必须在 1 到 6 之间。"}];
        }
        return nil;
    }

    for (NSArray<NSNumber *> *sample in samples) {
        if (sample.count != 4) {
            if (error) {
                *error = [NSError errorWithDomain:StallPredictorErrorDomain
                                             code:4
                                         userInfo:@{NSLocalizedDescriptionKey: @"每个 sample 必须包含 4 个特征：bw_mean_10s、bw_var_10s、buffer_now、video_bitrate。"}];
            }
            return nil;
        }
    }

    NSMutableArray<NSArray<NSNumber *> *> *padded = [NSMutableArray arrayWithCapacity:6];
    NSArray<NSNumber *> *firstSample = samples.firstObject;
    while (padded.count + samples.count < 6) {
        [padded addObject:firstSample];
    }
    [padded addObjectsFromArray:samples];
    return padded;
}

+ (double)cpuTimeSeconds {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return [self timeValueToSeconds:usage.ru_utime] + [self timeValueToSeconds:usage.ru_stime];
}

+ (double)timeValueToSeconds:(struct timeval)value {
    return (double)value.tv_sec + (double)value.tv_usec / 1000000.0;
}

+ (double)processCPUUsagePercent {
    thread_act_array_t threadList = NULL;
    mach_msg_type_number_t threadCount = 0;
    kern_return_t result = task_threads(mach_task_self_, &threadList, &threadCount);
    if (result != KERN_SUCCESS || threadList == NULL) {
        return 0.0;
    }

    double totalUsage = 0.0;
    for (mach_msg_type_number_t index = 0; index < threadCount; index += 1) {
        thread_basic_info_data_t info;
        mach_msg_type_number_t count = THREAD_INFO_MAX;
        kern_return_t infoResult = thread_info(threadList[index],
                                               THREAD_BASIC_INFO,
                                               (thread_info_t)&info,
                                               &count);
        if (infoResult == KERN_SUCCESS && (info.flags & TH_FLAGS_IDLE) == 0) {
            totalUsage += (double)info.cpu_usage / (double)TH_USAGE_SCALE * 100.0;
        }
    }

    vm_size_t size = (vm_size_t)(threadCount * sizeof(thread_t));
    vm_deallocate(mach_task_self_, (vm_address_t)threadList, size);
    return totalUsage;
}

+ (uint64_t)residentMemoryBytes {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    kern_return_t result = task_info(mach_task_self_,
                                     MACH_TASK_BASIC_INFO,
                                     (task_info_t)&info,
                                     &count);
    if (result != KERN_SUCCESS) {
        return 0;
    }
    return (uint64_t)info.resident_size;
}

@end
