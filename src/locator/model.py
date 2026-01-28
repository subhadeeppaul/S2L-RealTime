import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )

class UNetSmall(nn.Module):
    def __init__(self, in_ch=4, base=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)

        # Encoder
        self.enc1 = conv_block(in_ch, base)         # 4 -> 32
        self.enc2 = conv_block(base, base*2)        # 32 -> 64
        self.enc3 = conv_block(base*2, base*4)      # 64 -> 128

        # Bottleneck
        self.mid  = conv_block(base*4, base*4)      # 128 -> 128

        # Decoder
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)  # 128 -> 64
        self.dec2 = conv_block(base*2 + base*4, base*2)             # (64+128)=192 -> 64

        self.up1  = nn.ConvTranspose2d(base*2, base, 2, stride=2)   # 64 -> 32
        self.dec1 = conv_block(base + base*2, base)                 # (32+64)=96 -> 32

        self.out  = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)               # (B, 32, H, W)
        e2 = self.enc2(self.pool(e1))   # (B, 64, H/2, W/2)
        e3 = self.enc3(self.pool(e2))   # (B, 128, H/4, W/4)

        m  = self.mid(self.pool(e3))    # (B, 128, H/8, W/8)

        d2 = self.up2(m)                # (B, 64, H/4, W/4)
        d2 = torch.cat([d2, e3], dim=1) # (B, 192, H/4, W/4)
        d2 = self.dec2(d2)              # (B, 64, H/4, W/4)

        d1 = self.up1(d2)               # (B, 32, H/2, W/2)
        d1 = torch.cat([d1, e2], dim=1) # (B, 96, H/2, W/2)
        d1 = self.dec1(d1)              # (B, 32, H/2, W/2)

        d0 = F.interpolate(
            d1, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.out(d0)

