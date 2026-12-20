import torch
import torch.nn as nn
import torch.nn.functional as F
class LandcoverEmbedding(nn.Module):
    def __init__(self, num_classes=17, emb_dim=10, fuse_mode='add'):
        super().__init__()
        self.embedding = nn.Embedding(num_classes, emb_dim)
        self.proj = nn.Conv2d(emb_dim, 1, kernel_size=1)
        self.fuse_mode = fuse_mode
        if fuse_mode == 'concat':
            self.proj = nn.Conv2d(2, 1, kernel_size=1)

    def forward(self, landcover_ids, timesteps, ndvi_init):
        # 安全索引
        landcover_ids = landcover_ids.long()
        landcover_ids = torch.clamp(landcover_ids, 0, self.embedding.num_embeddings - 1)
        device = ndvi_init.device
        landcover_ids = landcover_ids.to(device)

        # embedding + 投影
        emb = self.embedding(landcover_ids).squeeze(1).permute(0,3,1,2)  # [B, emb_dim, H, W]
        emb = self.proj(emb)  # [B,1,H,W]
        emb = emb.unsqueeze(1).repeat(1, timesteps, 1, 1, 1)  # [B,T,1,H,W]

        # 融合 NDVI
        if self.fuse_mode == 'add':
            fused = ndvi_init + emb
        else:  # concat
            fused = torch.cat([ndvi_init, emb], dim=2)  # [B,T,2,H,W]
            B, T, C, H, W = fused.shape
            fused = fused.view(B*T, C, H, W)
            fused = self.proj(fused)
            fused = fused.view(B, T, 1, H, W)
        return fused

