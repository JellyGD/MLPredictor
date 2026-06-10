#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface StallPredictorRunResult : NSObject

@property(nonatomic, readonly) NSInteger iterations;
@property(nonatomic, readonly) NSInteger warmupIterations;
@property(nonatomic, readonly) double wallTimeMsTotal;
@property(nonatomic, readonly) double wallTimeMsAverage;
@property(nonatomic, readonly) double cpuUsagePercentBefore;
@property(nonatomic, readonly) double cpuUsagePercentAfter;
@property(nonatomic, readonly) double cpuUsagePercentAverage;
@property(nonatomic, readonly) uint64_t residentMemoryBytesBefore;
@property(nonatomic, readonly) uint64_t residentMemoryBytesAfter;
@property(nonatomic, readonly) double lastProbability;

- (instancetype)initWithIterations:(NSInteger)iterations
                  warmupIterations:(NSInteger)warmupIterations
                    wallTimeMsTotal:(double)wallTimeMsTotal
                  wallTimeMsAverage:(double)wallTimeMsAverage
              cpuUsagePercentBefore:(double)cpuUsagePercentBefore
               cpuUsagePercentAfter:(double)cpuUsagePercentAfter
             cpuUsagePercentAverage:(double)cpuUsagePercentAverage
          residentMemoryBytesBefore:(uint64_t)residentMemoryBytesBefore
           residentMemoryBytesAfter:(uint64_t)residentMemoryBytesAfter
                    lastProbability:(double)lastProbability NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
- (NSString *)summary;

@end

@interface StallPredictorRunner : NSObject

- (instancetype)initWithCompiledModelURL:(NSURL *)compiledModelURL error:(NSError **)error;
- (double)predictProbabilityWithSamples:(NSArray<NSArray<NSNumber *> *> *)samples error:(NSError **)error;
- (StallPredictorRunResult *_Nullable)runWithIterations:(NSInteger)iterations
                                       warmupIterations:(NSInteger)warmupIterations
                                                  error:(NSError **)error;

@end

NS_ASSUME_NONNULL_END
