#import <XCTest/XCTest.h>

#import "StallPredictorRunner.h"

@interface StallPredictorRunnerTests : XCTestCase
@end

@implementation StallPredictorRunnerTests

- (StallPredictorRunner *)makeRunner {
    NSURL *modelURL = [NSBundle bundleForClass:self.class].resourceURL;
    modelURL = [modelURL URLByAppendingPathComponent:@"StallPredictor.mlmodelc"];
    XCTAssertNotNil(modelURL);

    NSError *error = nil;
    StallPredictorRunner *runner = [[StallPredictorRunner alloc] initWithCompiledModelURL:modelURL error:&error];
    XCTAssertNotNil(runner, @"%@", error);
    return runner;
}

- (NSArray<NSArray<NSNumber *> *> *)samplesWithBandwidth:(double)bandwidth
                                        bandwidthVariance:(double)bandwidthVariance
                                                   buffer:(double)buffer
                                             videoBitrate:(double)videoBitrate {
    NSMutableArray<NSArray<NSNumber *> *> *samples = [NSMutableArray array];
    for (NSInteger index = 0; index < 6; index += 1) {
        [samples addObject:@[
            @(bandwidth),
            @(bandwidthVariance),
            @(buffer),
            @(videoBitrate)
        ]];
    }
    return samples;
}

- (double)probabilityForSamples:(NSArray<NSArray<NSNumber *> *> *)samples {
    StallPredictorRunner *runner = [self makeRunner];
    NSError *error = nil;
    double probability = [runner predictProbabilityWithSamples:samples error:&error];
    XCTAssertNil(error);
    XCTAssertGreaterThanOrEqual(probability, 0.0);
    XCTAssertLessThanOrEqual(probability, 1.0);
    return probability;
}

- (void)testStableNetworkScenarioReturnsValidProbability {
    NSArray *stableSamples = [self samplesWithBandwidth:12000000.0
                                      bandwidthVariance:100000000.0
                                                 buffer:12.0
                                           videoBitrate:2800000.0];

    double probability = [self probabilityForSamples:stableSamples];

    XCTAssertGreaterThanOrEqual(probability, 0.0);
    XCTAssertLessThanOrEqual(probability, 1.0);
}

- (void)testRiskyNetworkScenarioReturnsValidProbability {
    NSArray *riskySamples = [self samplesWithBandwidth:350000.0
                                     bandwidthVariance:2000000000000.0
                                                buffer:0.4
                                          videoBitrate:6500000.0];

    double probability = [self probabilityForSamples:riskySamples];

    XCTAssertGreaterThanOrEqual(probability, 0.0);
    XCTAssertLessThanOrEqual(probability, 1.0);
}

- (void)testRiskyNetworkProbabilityShouldExceedStableNetworkProbability {
    NSArray *stableSamples = [self samplesWithBandwidth:12000000.0
                                      bandwidthVariance:100000000.0
                                                 buffer:12.0
                                           videoBitrate:2800000.0];
    NSArray *riskySamples = [self samplesWithBandwidth:350000.0
                                     bandwidthVariance:2000000000000.0
                                                buffer:0.4
                                          videoBitrate:6500000.0];

    double stableProbability = [self probabilityForSamples:stableSamples];
    double riskyProbability = [self probabilityForSamples:riskySamples];

    NSLog(@"稳定网络概率：%.12f，高风险网络概率：%.12f", stableProbability, riskyProbability);
    XCTAssertGreaterThan(riskyProbability, stableProbability);
}

- (void)testVolatileBandwidthProbabilityShouldExceedStableNetworkProbability {
    NSArray *stableSamples = [self samplesWithBandwidth:12000000.0
                                      bandwidthVariance:100000000.0
                                                 buffer:12.0
                                           videoBitrate:2800000.0];
    NSArray *volatileSamples = @[
        @[@12000000.0, @100000000.0, @8.0, @2800000.0],
        @[@9000000.0, @500000000000.0, @6.0, @2800000.0],
        @[@2000000.0, @2000000000000.0, @4.0, @4500000.0],
        @[@800000.0, @2500000000000.0, @2.0, @6500000.0],
        @[@500000.0, @3000000000000.0, @1.0, @6500000.0],
        @[@300000.0, @3500000000000.0, @0.4, @6500000.0]
    ];

    double stableProbability = [self probabilityForSamples:stableSamples];
    double volatileProbability = [self probabilityForSamples:volatileSamples];

    NSLog(@"稳定网络概率：%.12f，带宽恶化概率：%.12f", stableProbability, volatileProbability);
    XCTAssertGreaterThan(volatileProbability, stableProbability);
}

- (void)testStartupSamplesAreFrontPaddedToSixSteps {
    NSArray *partialSamples = @[
        @[@12000000.0, @100000000.0, @8.0, @2800000.0],
        @[@3000000.0, @2000000000000.0, @2.0, @4500000.0],
        @[@500000.0, @3000000000000.0, @0.4, @6500000.0]
    ];

    double probability = [self probabilityForSamples:partialSamples];

    XCTAssertGreaterThanOrEqual(probability, 0.0);
    XCTAssertLessThanOrEqual(probability, 1.0);
}

@end
