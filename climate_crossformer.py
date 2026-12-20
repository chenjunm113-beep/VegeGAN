import torch
import torch.nn as nn
from einops import rearrange, repeat, reduce
from math import ceil, sqrt


class FullAttention(nn.Module):
    def __init__(self, scale=None, attention_dropout=0.1):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1./sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        return V.contiguous()

class AttentionLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_values=None, dropout=0.1):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = FullAttention(dropout)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out = self.inner_attention(queries, keys, values)
        out = out.view(B, L, -1)

        return self.out_projection(out)

class TwoStageAttentionLayer(nn.Module):
    def __init__(self, seg_num, factor, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.time_attention = AttentionLayer(d_model, n_heads, dropout=dropout)
        self.dim_sender = AttentionLayer(d_model, n_heads, dropout=dropout)
        self.dim_receiver = AttentionLayer(d_model, n_heads, dropout=dropout)
        self.factor = factor

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)

        self.MLP1 = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.MLP2 = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        B = x.shape[0]
        time_in = rearrange(x, 'b ts_d seg_num d_model -> (b ts_d) seg_num d_model')
        time_enc = self.time_attention(time_in, time_in, time_in)
        dim_in = time_in + self.dropout(time_enc)
        dim_in = self.norm1(dim_in)
        dim_in = dim_in + self.dropout(self.MLP1(dim_in))
        dim_in = self.norm2(dim_in)

        dim_send = rearrange(dim_in, '(b ts_d) seg_num d_model -> (b seg_num) ts_d d_model', b=B)
        
        seg_num = dim_send.shape[0] // B
        router = torch.randn(seg_num, self.factor, dim_send.shape[-1], device=dim_send.device)
        batch_router = repeat(router, 'seg_num factor d_model -> (repeat seg_num) factor d_model', repeat=B)

        dim_buffer = self.dim_sender(batch_router, dim_send, dim_send)
        dim_receive = self.dim_receiver(dim_send, dim_buffer, dim_buffer)
        dim_enc = dim_send + self.dropout(dim_receive)
        dim_enc = self.norm3(dim_enc)
        dim_enc = dim_enc + self.dropout(self.MLP2(dim_enc))
        dim_enc = self.norm4(dim_enc)

        final_out = rearrange(dim_enc, '(b seg_num) ts_d d_model -> b ts_d seg_num d_model', b=B)
        return final_out

class DSW_embedding(nn.Module):
    def __init__(self, seg_len, d_model):
        super().__init__()
        self.seg_len = seg_len
        self.linear = nn.Linear(seg_len, d_model)

    def forward(self, x):
        B, T, D = x.shape
        assert T % self.seg_len == 0
        x_segment = rearrange(x, 'b (seg_num seg_len) d -> (b d seg_num) seg_len', seg_len=self.seg_len)
        x_embed = self.linear(x_segment)
        x_embed = rearrange(x_embed, '(b d seg_num) d_model -> b d seg_num d_model', b=B, d=D)
        return x_embed

class SegMerging(nn.Module):
    def __init__(self, d_model, win_size, norm_layer=nn.LayerNorm):
        super().__init__()
        self.linear_trans = nn.Linear(win_size * d_model, d_model)
        self.norm = norm_layer(win_size * d_model)
        self.win_size = win_size

    def forward(self, x):
        B, D, L, dm = x.shape
        pad_num = L % self.win_size
        if pad_num != 0:
            pad_num = self.win_size - pad_num
            x = torch.cat([x, x[:, :, -pad_num:, :]], dim=-2)

        segs = [x[:, :, i::self.win_size, :] for i in range(self.win_size)]
        x = torch.cat(segs, dim=-1)
        x = self.norm(x)
        x = self.linear_trans(x)
        return x

class scale_block(nn.Module):
    def __init__(self, win_size, d_model, n_heads, d_ff, depth, dropout, seg_num, factor=10):
        super().__init__()
        self.merge_layer = SegMerging(d_model, win_size) if win_size > 1 else None
        self.encode_layers = nn.ModuleList([
            TwoStageAttentionLayer(seg_num, factor, d_model, n_heads, d_ff, dropout)
            for _ in range(depth)
        ])

    def forward(self, x):
        if self.merge_layer:
            x = self.merge_layer(x)
        for layer in self.encode_layers:
            x = layer(x)
        return x

class Encoder(nn.Module):
    def __init__(self, e_blocks, win_size, d_model, n_heads, d_ff, block_depth, dropout, in_seg_num=10, factor=10):
        super().__init__()
        self.encode_blocks = nn.ModuleList()
        self.encode_blocks.append(scale_block(1, d_model, n_heads, d_ff, block_depth, dropout, in_seg_num, factor))
        for i in range(1, e_blocks):
            seg_num = ceil(in_seg_num / win_size ** i)
            self.encode_blocks.append(scale_block(win_size, d_model, n_heads, d_ff, block_depth, dropout, seg_num, factor))

    def forward(self, x):
        features = [x]
        for block in self.encode_blocks:
            x = block(x)
            features.append(x)
        return features

class ClimateFeatureExtractor(nn.Module):
    def __init__(self, seg_len, d_model, e_blocks, win_size, n_heads, d_ff, block_depth, dropout, factor=10):
        super().__init__()
        self.seg_len = seg_len
        self.embed = DSW_embedding(seg_len, d_model)
        self.encoder = Encoder(e_blocks, win_size, d_model, n_heads, d_ff, block_depth, dropout,
                               in_seg_num=8, factor=factor)

    def forward(self, x):
        # x expected shape: [B, T, D]
        L = x.shape[1] // self.seg_len
        # set seg_num for first encode layer (dynamic)
        self.encoder.encode_blocks[0].encode_layers[0].seg_num = L
        embed = self.embed(x)
        encoded = self.encoder(embed)
        return encoded[-1]  # [B, ts_d, seg_num, d_model]


class DeltaMLPDecoder(nn.Module):
    def __init__(self, in_dim, out_frames=10, out_channels=1, out_h=256, out_w=256, hidden_mult=2):
        super().__init__()
        self.out_frames = out_frames
        self.out_channels = out_channels
        self.out_h = out_h
        self.out_w = out_w
        hidden = in_dim * hidden_mult
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_frames * out_channels * out_h * out_w)
        )

    def forward(self, x):
        """
        x: [B, in_dim]
        returns: [B, out_frames, out_channels, out_h, out_w]
        """
        B = x.size(0)
        out = self.mlp(x)
        out = out.view(B, self.out_frames, self.out_channels, self.out_h, self.out_w)
        return out


class CrossClimateDeltaPredictor(nn.Module):
    def __init__(self,
                 seg_len=10, d_model=128, e_blocks=3, win_size=2, n_heads=4, d_ff=512,
                 block_depth=1, dropout=0.1, factor=10,
                 out_frames=10, out_channels=1, out_h=256, out_w=256):
        super().__init__()
      
        # 注意：输入到 ClimateFeatureExtractor 需是 [B, T, D]
        self.encoder = ClimateFeatureExtractor(seg_len=seg_len,
                                               d_model=d_model,
                                               e_blocks=e_blocks,
                                               win_size=win_size,
                                               n_heads=n_heads,
                                               d_ff=d_ff,
                                               block_depth=block_depth,
                                               dropout=dropout,
                                               factor=factor)
        # decoder
        self.decoder = DeltaMLPDecoder(in_dim=d_model,
                                       out_frames=out_frames,
                                       out_channels=out_channels,
                                       out_h=out_h,
                                       out_w=out_w,
                                       hidden_mult=2)

    def forward(self, climate):
        """
        climate: [B, 15, 160, 2, 2]
        returns: delta_ndvi: [B, out_frames, 1, 256, 256]
        """
        B, C, T, H, W = climate.shape
        # flatten channels+spatial per time step: D = C * H * W  (here 15*2*2=60)
        x = rearrange(climate, 'b c t h w -> b t (c h w)')  # [B, T, D]
        # encoder -> [B, ts_d, seg_num, d_model]
        enc = self.encoder(x)
        # aggregate encoder output to a single vector per sample
        # 常见做法：对 ts_d 与 seg_num 做 mean pool
        agg = enc.mean(dim=(1, 2))  # [B, d_model]
        # decode to NDVI delta frames
        delta = self.decoder(agg)   # [B, out_frames, 1, 256, 256]
        return delta


