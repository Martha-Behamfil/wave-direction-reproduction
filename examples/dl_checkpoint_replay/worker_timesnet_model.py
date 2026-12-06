import math
import torch
import torch.nn as nn

CTX = 168
HIST_C = 12
AUX_DIM = 358


class TxTimesNet(nn.Module):
    'TxTimesNet.'

    def __init__(self, tgt_dim, out_dim, d_model=128):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.input_proj = nn.Linear(HIST_C, d_model)
        self.d_model = d_model
        
        self.inception = nn.ModuleList([
            nn.Conv2d(d_model, d_model//4, kernel_size=k, padding=k//2)
            for k in [1, 3, 5, 7]])
        self.bn = nn.BatchNorm2d(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(d_model + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def forward(self, h, aux, pt, tf):
        B, T, C = h.shape
        x = self.input_proj(h)  # (B,T,d)
        
        x_freq = torch.fft.rfft(x, dim=1)
        period = torch.argmax(x_freq.abs().mean(dim=(0,2))).item() + 1
        period = max(min(period, T//2), 2)
        
        pad = (period - T % period) % period
        if pad > 0:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        n_rows = x.shape[1] // period
        x_2d = x.reshape(B, n_rows, period, self.d_model).permute(0, 3, 1, 2)  # (B,d,H,W)
        # Inception 2D
        inc = torch.cat([conv(x_2d) for conv in self.inception], dim=1)  # (B,d,H,W)
        inc = self.bn(inc)
        inc = torch.nn.functional.relu(inc)
        
        x_back = inc.permute(0, 2, 3, 1).reshape(B, -1, self.d_model)[:, :T]
        x_out = self.norm(x[:, :T] + x_back)
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([x_out[:, -1], z, tf], dim=1))
