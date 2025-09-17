# src/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# Module Inception - "Viên gạch" chính của kiến trúc
# ==============================================================================
class InceptionModule(nn.Module):
    """
    Module Inception cơ bản với các nhánh 1x1, 3x3, 5x5 và max-pooling.
    """
    def __init__(self, in_channels, n1x1, n3x3_reduce, n3x3, n5x5_reduce, n5x5, pool_proj):
        super(InceptionModule, self).__init__()

        # Nhánh 1: Chỉ có một lớp tích chập 1x1.
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, n1x1, kernel_size=1),
            nn.ReLU(True),
        )

        # Nhánh 2: Lớp 1x1 (giảm chiều) theo sau bởi lớp 3x3.
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, n3x3_reduce, kernel_size=1),
            nn.ReLU(True),
            nn.Conv2d(n3x3_reduce, n3x3, kernel_size=3, padding=1),
            nn.ReLU(True),
        )

        # Nhánh 3: Lớp 1x1 (giảm chiều) theo sau bởi lớp 5x5.
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, n5x5_reduce, kernel_size=1),
            nn.ReLU(True),
            nn.Conv2d(n5x5_reduce, n5x5, kernel_size=5, padding=2),
            nn.ReLU(True),
        )

        # Nhánh 4: Lớp Max Pooling theo sau bởi lớp 1x1.
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.ReLU(True),
        )

    def forward(self, x):
        branch1_out = self.branch1(x)
        branch2_out = self.branch2(x)
        branch3_out = self.branch3(x)
        branch4_out = self.branch4(x)
        
        return torch.cat([branch1_out, branch2_out, branch3_out, branch4_out], 1)


# ==============================================================================
# Model Chính - DigitClassifier (Tên Mới)
# ==============================================================================
class DigitClassifier(nn.Module): 
    """
    Mạng nơ-ron tích chập sử dụng các khối Inception để phân loại chữ số.
    """
    def __init__(self):
        super(DigitClassifier, self).__init__()

        self.pre_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(True),
        )

        self.a3 = InceptionModule(16, 8, 12, 16, 4, 8, 8)
        self.b3 = InceptionModule(40, 16, 16, 24, 8, 16, 16)
        
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc = nn.Linear(72 * 14 * 14, 10)

    def forward(self, x):
        x = self.pre_layers(x)
        x = self.a3(x)
        x = self.b3(x)
        x = self.maxpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x