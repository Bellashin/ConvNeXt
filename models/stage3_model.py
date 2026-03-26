import torch.nn as nn
from models.stage2_model import Stage2Depthwise

class InvertedBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        mid_channels = in_channels*4

        self.depthwiseconv7 = nn.Conv2d(in_channels, in_channels, kernel_size=7, stride=stride, padding=3, groups=in_channels, bias=False)
        self.Bn1 = nn.BatchNorm2d(in_channels)

        self.Conv2 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.Bn2 = nn.BatchNorm2d(mid_channels)
        self.gelu = nn.GeLU()

        self.Conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.Bn3 = nn.BatchNorm2d(out_channels)
        
        self.shortcut=nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels or stride != 1 else nn.Identity()

        def forward(self, x):
            out = self.Bn1(self.depthwiseconv7(x))
            out = self.gelu(self.Bn2(self.Conv2(out)))
            out = self.Bn3(self.Conv3(out))
            return out+self.shortcut(x)
        
    class Stage3Inverted(Stage2Depthwise):
        def _make_block(self, in_channels, out_channels, stride=1):
            return InvertedBottleneck(in_channels, out_channels, stride)
