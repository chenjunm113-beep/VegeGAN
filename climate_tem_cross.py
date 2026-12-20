import torch
from torch import nn
import torch.nn.functional as F
from climate_crossformer import ClimateFeatureExtractor
from einops import rearrange, repeat
from torch import einsum

class TEM_Cross_Attn(nn.Module):
    def __init__(self,
                 n_channels=10, n_classes=10, base_c=64, bilinear=True,
                 d_model=128, seg_len=10, e_blocks=3, win_size=2, n_heads=4,
                 d_ff=512, block_depth=1, dropout=0.1, factor=10):
        super().__init__()
        self.bilinear = bilinear

        # === U-Net 编码器 ===
        self.inc = DoubleConv(n_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor_ = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor_)
        self.up1 = Up(base_c * 16, base_c * 8 // factor_, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor_, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor_, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.outc = OutConv(base_c, n_classes)
        self.gamma = nn.Parameter(torch.ones(1, n_classes, 1, 1) * 0.5)

        self.climate_encoder = ClimateFeatureExtractor(
            seg_len=seg_len, d_model=d_model, e_blocks=e_blocks, win_size=win_size,
            n_heads=n_heads, d_ff=d_ff, block_depth=block_depth, dropout=dropout, factor=factor
        )

        ch = base_c * 16 // factor_
        self.x5_to_64 = nn.Conv2d(ch, 64, kernel_size=1)
        self.x5_restore = nn.Conv2d(64, ch, kernel_size=1)

        self.attn = MultiModalAttention(query_dim=64, context_dim=64, heads=4, dim_head=32)

        self.climate_fc = nn.Linear(d_model, 64 * 16 * 16)

    def forward(self, x, climate, use_climate=True):

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)   # (B, 1024, 16, 16)

        B, C, T, H, W = climate.shape
        climate_flat = rearrange(climate, 'b c t h w -> b t (c h w)')
        if use_climate:
            climate_enc = self.climate_encoder(climate_flat)
            climate_vec = climate_enc.mean(dim=(1, 2))
            climate_feat = self.climate_fc(climate_vec).view(B, 64, 16, 16)
        else:
            climate_feat = None

        x5_reduced = self.x5_to_64(x5)  
        q = rearrange(x5_reduced, 'b c h w -> b (h w) c')
        if use_climate:
            ctx = rearrange(climate_feat, 'b c h w -> b (h w) c')
        else:
            
            ctx = q
        fused = self.attn(q, ctx)
        fused = rearrange(fused, 'b (h w) c -> b c h w', h=16, w=16)
        fused = self.x5_restore(fused)
        # === 解码 ===
        x = self.up1(fused, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.outc(x) * self.gamma
        return x


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel=3, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.utils.spectral_norm(
                nn.Conv2d(
                    in_channels, mid_channels, kernel_size=kernel, padding=kernel // 2
                )
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
            nn.utils.spectral_norm(
                nn.Conv2d(
                    mid_channels, out_channels, kernel_size=kernel, padding=kernel // 2
                )
            ),
        )
        self.single_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.utils.spectral_norm(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=kernel, padding=kernel // 2
                )
            ),
        )

    def forward(self, x):
        shortcut = self.single_conv(x)
        x = self.double_conv(x)
        x = x + shortcut
        return x


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, kernel=3):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels, kernel),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, kernel=3):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(
                in_channels, out_channels, kernel=kernel, mid_channels=in_channels // 2
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels, kernel)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # CHW
        diffY = x2.shape[2] - x1.shape[2]
        diffX = x2.shape[3] - x1.shape[3]
        x1 = F.pad(
            x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2]
        )
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)
        
def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

class MultiModalAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)
        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None):
        h = self.heads
        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h=h)
            sim.masked_fill_(~mask, max_neg_value)

        attn = sim.softmax(dim=-1)
        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)
        
        
        
        
