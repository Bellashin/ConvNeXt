import torch
import torch.nn as nn
from models.stage4_model import Stage4Micro, MicroBlock

class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2)
    
    def forward(self,x):
        x = x.permute(0,2,3,1)
        x = self.norm(x)
        x = x.permute(0,3,1,2)
        x = self.conv(x)
        return x


class Stage5ConvNeXt(Stage4Micro):
    def __init__(self, num_classes=100):
        super().__init__(num_classes=num_classes)

        self.Downsample1 = DownSample(self.widths[0], self.widths[1])
        self.Downsample2 = DownSample(self.widths[1], self.widths[2])
        self.Downsample3 = DownSample(self.widths[2], self.widths[3])

        self.layer2 = self._make_layer(self.widths[1], self.widths[1], self.stage_ratio[1], stride=1)
        self.layer3 = self._make_layer(self.widths[2], self.widths[2], self.stage_ratio[2], stride=1)
        self.layer4 = self._make_layer(self.widths[3], self.widths[3], self.stage_ratio[3], stride=1)
        
    
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)

        x = self.Downsample1(x)
        x = self.layer2(x)

        x = self.Downsample2(x)
        x = self.layer3(x)

        x = self.Downsample3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.head(x)

        return x
    
        