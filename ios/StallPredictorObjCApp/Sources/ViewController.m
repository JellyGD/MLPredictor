#import "ViewController.h"

#import "StallPredictorRunner.h"

@interface ViewController ()

@property(nonatomic, strong) UILabel *statusLabel;
@property(nonatomic, strong) UIButton *runButton;
@property(nonatomic, strong) UITextView *resultTextView;

@end

@implementation ViewController

- (void)viewDidLoad {
    [super viewDidLoad];
    self.title = @"Core ML 性能测试";
    self.view.backgroundColor = UIColor.systemBackgroundColor;
    [self buildInterface];
}

- (void)buildInterface {
    UILabel *titleLabel = [[UILabel alloc] init];
    titleLabel.translatesAutoresizingMaskIntoConstraints = NO;
    titleLabel.text = @"卡顿预测模型";
    titleLabel.font = [UIFont boldSystemFontOfSize:28.0];
    titleLabel.numberOfLines = 0;

    self.statusLabel = [[UILabel alloc] init];
    self.statusLabel.translatesAutoresizingMaskIntoConstraints = NO;
    self.statusLabel.text = @"准备就绪";
    self.statusLabel.textColor = UIColor.secondaryLabelColor;
    self.statusLabel.font = [UIFont preferredFontForTextStyle:UIFontTextStyleSubheadline];

    self.runButton = [UIButton buttonWithType:UIButtonTypeSystem];
    self.runButton.translatesAutoresizingMaskIntoConstraints = NO;
    [self.runButton setTitle:@"开始测试" forState:UIControlStateNormal];
    self.runButton.titleLabel.font = [UIFont boldSystemFontOfSize:17.0];
    self.runButton.backgroundColor = UIColor.systemBlueColor;
    [self.runButton setTitleColor:UIColor.whiteColor forState:UIControlStateNormal];
    self.runButton.layer.cornerRadius = 8.0;
    [self.runButton addTarget:self action:@selector(runBenchmark) forControlEvents:UIControlEventTouchUpInside];

    self.resultTextView = [[UITextView alloc] init];
    self.resultTextView.translatesAutoresizingMaskIntoConstraints = NO;
    self.resultTextView.text = @"点击“开始测试”，在当前真机上执行 Objective-C Core ML 模型并记录实时性能数据。";
    self.resultTextView.font = [UIFont monospacedSystemFontOfSize:15.0 weight:UIFontWeightRegular];
    self.resultTextView.editable = NO;
    self.resultTextView.selectable = YES;
    self.resultTextView.backgroundColor = UIColor.secondarySystemBackgroundColor;
    self.resultTextView.layer.cornerRadius = 8.0;
    self.resultTextView.textContainerInset = UIEdgeInsetsMake(12.0, 12.0, 12.0, 12.0);

    UIStackView *stackView = [[UIStackView alloc] initWithArrangedSubviews:@[
        titleLabel,
        self.statusLabel,
        self.runButton,
        self.resultTextView
    ]];
    stackView.translatesAutoresizingMaskIntoConstraints = NO;
    stackView.axis = UILayoutConstraintAxisVertical;
    stackView.spacing = 14.0;
    [self.view addSubview:stackView];

    UILayoutGuide *safeArea = self.view.safeAreaLayoutGuide;
    [NSLayoutConstraint activateConstraints:@[
        [stackView.leadingAnchor constraintEqualToAnchor:safeArea.leadingAnchor constant:16.0],
        [stackView.trailingAnchor constraintEqualToAnchor:safeArea.trailingAnchor constant:-16.0],
        [stackView.topAnchor constraintEqualToAnchor:safeArea.topAnchor constant:16.0],
        [stackView.bottomAnchor constraintEqualToAnchor:safeArea.bottomAnchor constant:-16.0],
        [self.runButton.heightAnchor constraintEqualToConstant:48.0],
        [self.resultTextView.heightAnchor constraintGreaterThanOrEqualToConstant:300.0]
    ]];
}

- (void)runBenchmark {
    self.runButton.enabled = NO;
    [self.runButton setTitle:@"测试中" forState:UIControlStateNormal];
    self.statusLabel.text = @"正在执行 Objective-C Core ML 推理测试...";
    self.resultTextView.text = @"测试中...";

    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSString *output = nil;
        NSURL *modelURL = [NSBundle.mainBundle URLForResource:@"StallPredictor" withExtension:@"mlmodelc"];
        if (!modelURL) {
            output = @"错误：App 包内缺少 StallPredictor.mlmodelc 模型资源。";
            [self finishWithOutput:output];
            return;
        }

        NSError *error = nil;
        StallPredictorRunner *runner = [[StallPredictorRunner alloc] initWithCompiledModelURL:modelURL error:&error];
        if (!runner) {
            output = [NSString stringWithFormat:@"错误：%@", error.localizedDescription];
            [self finishWithOutput:output];
            return;
        }

        StallPredictorRunResult *result = [runner runWithIterations:1000 warmupIterations:0 error:&error];
        if (!result) {
            output = [NSString stringWithFormat:@"错误：%@", error.localizedDescription];
            [self finishWithOutput:output];
            return;
        }

        output = [result summary];
        NSLog(@"卡顿预测模型 Objective-C 真机性能测试开始");
        NSLog(@"%@", output);
        NSLog(@"卡顿预测模型 Objective-C 真机性能测试结束");
        [self finishWithOutput:output];
    });
}

- (void)finishWithOutput:(NSString *)output {
    dispatch_async(dispatch_get_main_queue(), ^{
        self.resultTextView.text = output;
        self.statusLabel.text = @"测试完成";
        [self.runButton setTitle:@"开始测试" forState:UIControlStateNormal];
        self.runButton.enabled = YES;
    });
}

@end
