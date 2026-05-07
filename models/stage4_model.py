import torch.nn as nn
from models.stage3_model import Stage3Inverted

class MicroBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        mid_channels = in_channels*4
        
        self.depthwiseconv7 = nn.Conv2d(in_channels, in_channels, kernel_size=7, stride=stride, padding=3, groups=in_channels, bias=True)
        self.Ln = nn.LayerNorm(in_channels)

        self.Conv2 = nn.Linear(in_channels, mid_channels)
        self.gelu = nn.GELU()
        self.Conv3 =nn.Linear(mid_channels, out_channels)

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True)
        ) if in_channels != out_channels or stride !=1 else nn.Identity()
    
    def forward(self, x):
        residual = x
        out = self.depthwiseconv7(x)
        out = out.permute(0,2,3,1)
        out = self.Ln(out)
        out = self.Conv2(out)
        out = self.gelu(out)
        out = self.Conv3(out)
        out = out.permute(0,3,1,2)

        return out+self.shortcut(residual)
    
class Stage4Micro(Stage3Inverted):
    def _make_block(self, in_channels, out_channels, stride=1):
        return MicroBlock(in_channels, out_channels, stride)
    
'''
permute을 적용하는 이유
LN은 input 을 (B, H, W, C)로 받지만,
기본 shape 가 (B, C, H, W)로 설정되어있기 때문에 permute로 바꿔야 한다
> Conv2D를 쓸 수 없기 때문에 nn.Linear를 사용한다 
> LN도 bias를 학습하지만, nn.Linear에 bias가 없으면 표현력이 줄어들기 때문에 bias = True로 설정한다

'''