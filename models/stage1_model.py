# Stage1; macro design
import torch
import torch.nn as nn

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        mid_channels = out_channels//self.expansion

        self.Conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.Bn1 = nn.BatchNorm2d(mid_channels)
        self.Conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.Bn2 = nn.BatchNorm2d(mid_channels)
        self.Conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.Bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels or stride != 1 else nn.Identity()

    def forward(self,x):
        out = self.relu(self.Bn1(self.Conv1(x)))
        out = self.relu(self.Bn2(self.Conv2(out)))
        out = self.Bn3(self.Conv3(out))
        return self.relu(out+self.shortcut(x))
        
class Stage1Macro(nn.Module):
    widths = [256, 512, 1024, 2048]
    stage_ratio =[3, 3, 9, 3]
    stem_channels = 64

    def __init__(self, num_classes=100):
        super().__init__()

        self.stem = self._build_stem()
        self.layer1 = self._make_layer(self.stem_channels, self.widths[0], self.stage_ratio[0], stride=1)
        self.layer2 = self._make_layer(self.widths[0], self.widths[1], self.stage_ratio[1], stride=2)
        self.layer3 = self._make_layer(self.widths[1], self.widths[2], self.stage_ratio[2], stride=2)
        self.layer4 = self._make_layer(self.widths[2], self.widths[3], self.stage_ratio[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(self.widths[3], num_classes)

        self._init_weights()
    
    def _build_stem(self):
        return nn.Sequential(
            nn.Conv2d(3, self.stem_channels, kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(self.stem_channels),
            nn.ReLU(inplace=True)
        )
    
    def _make_block(self, in_channels, out_channels, stride=1):
        return Bottleneck(in_channels, out_channels, stride)
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers =[self._make_block(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(self._make_block(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.head(x)
        return x
        
        
'''
Shortcut 진행할 때,
in_channels != out_channels (채널 수가 다를 때)
stride != 1 (spatial size가 다를 때)
> 1x1 Conv로 차원을 맞춰서 진행

차원 맞출 필요가 없는 경우
> nn.Identity()로 그대로 진행
'''