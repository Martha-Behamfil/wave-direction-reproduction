import math
import torch
import torch.nn as nn

CTX = 168
HIST_C = 12
AUX_DIM = 358

from official_autocorrelation import AutoCorrelation


class TxAutoformer(nn.Module):
    'TxAutoformer.'
    def __init__(self, tgt_dim, out_dim, d_model=128):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.input_proj = nn.Linear(12, d_model)  # HIST_C=12
        
        self.W_query = nn.Linear(d_model, d_model)
        self.W_key = nn.Linear(d_model, d_model)
        self.W_value = nn.Linear(d_model, d_model)
        self.autocorr = AutoCorrelation(factor=1, attention_dropout=0.1)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model*2), nn.GELU(), nn.Linear(d_model*2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.moving_avg = 25
        self.trend_proj = nn.Linear(12, d_model)
        self.aux = nn.Sequential(nn.Linear(358, 128), nn.ReLU())  # AUX_DIM=358
        self.head = nn.Sequential(nn.Linear(d_model + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def forward(self, h, aux, pt, tf):
        B, T, C = h.shape
        
        trend = torch.nn.functional.avg_pool1d(h.permute(0,2,1), kernel_size=self.moving_avg,
                                                stride=1, padding=self.moving_avg//2).permute(0,2,1)
        seasonal = h - trend
        x = self.input_proj(seasonal)  # (B,T,d)
        
        
        Q = self.W_query(x).unsqueeze(2)  # (B,T,1,d)
        K = self.W_key(x).unsqueeze(2)
        V = self.W_value(x).unsqueeze(2)
        corr_out, _ = self.autocorr(Q, K, V, None)  
        corr_out = corr_out.squeeze(2)  
        x = self.norm1(x + corr_out)
        x = self.norm2(x + self.ff(x))
        trend_feat = self.trend_proj(trend[:, -1])
        z = self.aux(aux)
        return self.head(torch.cat([x[:, -1] + trend_feat, z, tf], dim=1))
