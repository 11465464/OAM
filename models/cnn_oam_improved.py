# 创建新文件: models/cnn_oam_improved.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_OAM_Improved(nn.Module):
    """改进的CNN模型，使用GroupNorm替代BatchNorm"""

    def __init__(self, num_classes=16, image_size=224):
        super().__init__()

        # 使用GroupNorm替代BatchNorm，避免测试时的统计量问题
        self.features = nn.Sequential(
            # 224x224 -> 112x112
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),  # GroupNorm替代BatchNorm
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            # 残差块1
            self._make_residual_block(64, 64, 2),

            # 残差块2
            self._make_residual_block(64, 128, 2, stride=2),

            # 残差块3
            self._make_residual_block(128, 256, 2, stride=2),

            # 残差块4
            self._make_residual_block(256, 512, 2, stride=2),
        )

        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),  # 增加Dropout
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        # 初始化权重
        self._initialize_weights()

        print(f"初始化改进的CNN模型:")
        print(f"  - 输入尺寸: {image_size}x{image_size}")
        print(f"  - 输出类别: {num_classes}")
        print(f"  - 使用GroupNorm替代BatchNorm")

    def _make_residual_block(self, in_channels, out_channels, num_blocks, stride=1):
        """创建残差块"""
        layers = []

        # 第一个块可能包含下采样
        layers.append(ResidualBlock_Improved(in_channels, out_channels, stride))

        # 后续块
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock_Improved(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class ResidualBlock_Improved(nn.Module):
    """改进的残差块，使用GroupNorm"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_channels)  # GroupNorm
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_channels)  # GroupNorm

        # 下采样连接
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.GroupNorm(8, out_channels)  # GroupNorm
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.gn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


# 简单的CNN版本
class SimpleCNN_OAM_Improved(nn.Module):
    """改进的简单CNN模型，不使用BatchNorm"""

    def __init__(self, num_classes=16):
        super().__init__()

        self.features = nn.Sequential(
            # 224x224 -> 112x112
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 112x112 -> 56x56

            # 56x56 -> 28x28
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 56x56 -> 28x28

            # 28x28 -> 14x14
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 28x28 -> 14x14

            # 14x14 -> 7x7
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x