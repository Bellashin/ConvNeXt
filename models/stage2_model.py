# Stage2; Depthwise conv

import torch.nn as nn
from models.stage1_model import Stage1Macro

class DepthwiseBottleneck(nn.Module):
    expansion =4

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        mid_channels = out_channels//self.expansion

        self.Conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.Bn1 = nn.BatchNorm2d(mid_channels)

        #depthwise conv
        self.Conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, group=mid_channels, bias=False)
        self.Bn2 = nn.BatchNorm2d(mid_channels)

        self.Conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.Bn3 = nn.BatchNorm2d(out_channels)

        self.relu=nn.ReLU(inplace=True)

        self.shortcut=nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels or stride != 1 else nn.Identity()
    
    def forward(self, x):
        out = self.relu(self.Bn1(self.Conv1(x)))
        out = self.relu(self.Bn2(self.Conv2(out)))
        out = self.relu(self.Bn2(self.Conv3(out)))
        return self.relu(out+self.short)

class Stage2Depthwise(Stage1Macro):
    widths =[96, 192, 384, 768]
    stem_channels = 96

    #override    
    def _make_block(self, in_channels, out_channels, stride=1):
        return DepthwiseBottleneck(in_channels, out_channels, stride)