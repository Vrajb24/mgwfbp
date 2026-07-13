"""A small self-contained CNN for trying out MG-WFBP / bypass.

~20 gradient tensors, ImageNet-shaped input (3x224x224) — big enough that the
grouping does something, small enough to run anywhere. For real models use
torchvision names (resnet50, vgg16, mobilenet_v2) via --model in train_simple.py.
"""
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        chans = [3, 32, 64, 128, 256]
        layers = []
        for cin, cout in zip(chans, chans[1:]):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1),
                       nn.BatchNorm2d(cout),
                       nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(chans[-1], num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(x)
