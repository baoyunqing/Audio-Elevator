#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============ 工具：正弦位置编码 ============
def sinusoidal_positional_encoding(seq_len: int, dim: int, device):
    pe = torch.zeros(seq_len, dim, device=device)
    position = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # [T, d]

# ============ 模块：前馈网络 ============
class FeedForward(nn.Module):
    def __init__(self, d_model, expansion=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)

# ============ 模块：Cross-Attention Block（带残差和Norm） ============
class CrossAttnBlock(nn.Module):
    def __init__(self, d_model=128, n_heads=4, dropout=0.0, ff_expansion=4):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ff = FeedForward(d_model, expansion=ff_expansion, dropout=dropout)
        self.norm_ff = nn.LayerNorm(d_model)

    def forward(self, q, kv):
        # q, kv: [B, Nq, d], [B, Nk, d]
        q_ = self.norm_q(q)
        kv_ = self.norm_kv(kv)
        out, _ = self.attn(q_, kv_, kv_)          # [B, Nq, d]
        q = q + self.dropout(out)                 # 残差
        out_ff = self.ff(self.norm_ff(q))
        q = q + out_ff
        return q

# ============ 模块：Self-Attention Block（用于latent内部处理） ============
class SelfAttnBlock(nn.Module):
    def __init__(self, d_model=128, n_heads=4, dropout=0.0, ff_expansion=4):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ff = FeedForward(d_model, expansion=ff_expansion, dropout=dropout)
        self.norm_ff = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [B, N, d]
        x_ = self.norm(x)
        out, _ = self.attn(x_, x_, x_)
        x = x + self.dropout(out)
        out_ff = self.ff(self.norm_ff(x))
        x = x + out_ff
        return x

# ============ 主干：轻量级 1D 特征嵌入（Conv1d） ============
class Conv1DFeature(nn.Module):
    def __init__(self, in_ch=1, d_model=128):
        super().__init__()
        # 轻量卷积堆叠，不改变时长 T
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(64, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):  # x: [B, 1, T]
        feats = self.net(x)          # [B, d_model, T]
        feats = feats.transpose(1, 2)  # [B, T, d_model]
        feats = self.proj(feats)     # [B, T, d_model]
        return feats

# ============ INP-Former-1D（简化版，参数量小） ============
class INP_Former(nn.Module):
    """
    输入: 波形 [B, 1, T]
    INP: K 个 latent tokens [B, K, d_model]（每条音频单独优化）
    输出: 重建波形 [B, 1, T]
    """
    def __init__(self, T=12000, d_model=128, n_heads=4, K=6, enc_layers=2, dec_layers=1, dropout=0.0):
        super().__init__()
        self.T = T
        self.d_model = d_model
        self.K = K

        # 序列嵌入
        self.feat = Conv1DFeature(in_ch=1, d_model=d_model)

        # 可学习的全局偏置 latent（作为先验初始化，可选）
        self.global_latent = nn.Parameter(torch.randn(1, K, d_model) * 0.02)

        # 编码器：latent <-cross- kv(sequence) ，重复 enc_layers 次，期间加一点 latent 自注意力
        self.enc_blocks = nn.ModuleList([
            nn.ModuleList([
                CrossAttnBlock(d_model, n_heads, dropout),
                SelfAttnBlock(d_model, n_heads, dropout),
            ])
            for _ in range(enc_layers)
        ])

        # 解码器：time_query <-cross- kv(latent)，重复 dec_layers 次
        self.dec_blocks = nn.ModuleList([
            CrossAttnBlock(d_model, n_heads, dropout)
            for _ in range(dec_layers)
        ])

        # 输出头：将 [B,T,d] -> [B,1,T]
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x, latents=None):
        """
        x: [B, 1, T]
        latents: [B, K, d_model]，若为 None 则使用全局先验复制
        """
        B, _, T = x.shape
        assert T == self.T, f"Expected T={self.T}, got {T}"

        # 序列特征 + 位置编码
        seq = self.feat(x)  # [B, T, d]
        pe = sinusoidal_positional_encoding(T, self.d_model, device=x.device)  # [T, d]
        seq = seq + pe.unsqueeze(0)

        # latent 初始化
        if latents is None:
            latents = self.global_latent.repeat(B, 1, 1)  # [B, K, d]
        # 编码器：latent cross-attend to seq
        z = latents
        for cross, selfblk in self.enc_blocks:
            z = cross(z, seq)    # [B, K, d]
            z = selfblk(z)       # [B, K, d]

        # 解码器：time queries cross-attend to latent
        yfeat = seq
        for cross in self.dec_blocks:
            yfeat = cross(yfeat, z)  # [B, T, d]

        y = self.out_proj(yfeat).transpose(1, 2)  # [B, 1, T]
        y = torch.tanh(y)  # 假设输入规范化到[-1,1]，可去掉/替换
        return y, z

    
    

