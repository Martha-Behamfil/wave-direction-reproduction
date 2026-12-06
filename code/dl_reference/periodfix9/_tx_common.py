# -*- coding: utf-8 -*-
'Tx common.'





import sys, os, gc, json
import numpy as np
import math
import torch
import torch.nn as nn

SRC = 'local_inputs/P081/src'
sys.path.insert(0, SRC)
from predictor import Predictor
from _chunked_build import chunked_build_h10
from _slow11_frozen import compute_slow11_f64

WD = os.environ.get("OE_RUN_DIR", 'local_inputs/P082/project_data')
D = os.path.join(WD, "e2_data")
CTX = 168
HIST_C = 12
AUX_DIM = 347 + 11
CH_NAMES = ["mwd_sin","mwd_cos","mdww_sin","mdww_cos","mdts_sin","mdts_cos",
            "u10","v10","cal_sin(doy)","cal_cos(doy)",'hr_sin (hour)','hr_cos (hour)']

def load_axis():
    'Load axis.'
    feat = np.load(os.path.join(D, "feat.npy"))
    year = np.load(os.path.join(D, "year.npy"))
    T, n, _ = feat.shape
    p = Predictor()
    if os.environ.get("OE_AXIS_CLOCK"):
        from cached_aux import load_clock
        doy, hour = load_clock()
    else:
        doy, hour = [], []
        for y in range(2001, 2027):
            for h in ("1-6", "7-12"):
                rec = p._load_pair(y, h)
                if rec is None: continue
                doy.append(rec["doy"]); hour.append(rec["hour"])
        doy = np.concatenate(doy); hour = np.concatenate(hour)
    m0 = p.m0_deg(doy, hour)
    ax = dict(
        feat=feat, year=year, T=T, n=n, p=p, doy=doy, hour=hour,
        M0S=np.sin(np.deg2rad(m0)).astype(np.float32),
        M0C=np.cos(np.deg2rad(m0)).astype(np.float32),
        CALS=np.sin(2*np.pi*doy/365.25).astype(np.float32),
        CALC=np.cos(2*np.pi*doy/365.25).astype(np.float32),
        HRS=np.sin(2*np.pi*hour/24.0).astype(np.float32),
        HRC=np.cos(2*np.pi*hour/24.0).astype(np.float32),
        _u=feat[:, :, 6].copy(), _v=feat[:, :, 7].copy(),
        tr_hi=int(np.argmax(year == 2024)), te_lo=int(np.argmax(year == 2025)),
    )
    del m0
    ax["_true"] = {}
    for vi, vname in enumerate(["mwd", "mdww", "mdts"]):
        s = np.nan_to_num(feat[:,:,2*vi], 0); c = np.nan_to_num(feat[:,:,2*vi+1], 0)
        ax["_true"][vname] = np.mod(np.rad2deg(np.arctan2(s, c)), 360).astype(np.float32)
    ax["SLOW11"] = compute_slow11_f64(feat[:, :, 6], feat[:, :, 7], doy)
    return ax

def channel_stats(ax):
    'Channel stats.'

    feat, tr_hi = ax["feat"], ax["tr_hi"]
    mean = np.zeros(HIST_C, np.float32); std = np.ones(HIST_C, np.float32)
    for ci in range(8):
        mean[ci] = np.nanmean(feat[:tr_hi, :, ci]); std[ci] = np.nanstd(feat[:tr_hi, :, ci])
    for ci, key in [(8, "CALS"), (9, "CALC"), (10, "HRS"), (11, "HRC")]:
        mean[ci] = ax[key][:tr_hi].mean(); std[ci] = ax[key][:tr_hi].std()
    std[std == 0] = 1.0
    return mean, std

NORM_SPEC = ('Standardise the first eight columns (mwd, mdww and mdts sine/cosine, plus u10 and v10) using the training period.'
             'The last four columns encode day-of-year and hour as sine and cosine. Use their original bounded values and record their mean and variance.')

def make_build_hist(ax, mean, std):
    feat, CALS, CALC, HRS, HRC = ax["feat"], ax["CALS"], ax["CALC"], ax["HRS"], ax["HRC"]
    def build_hist(t, pt):
        t = np.asarray(t); pt = np.asarray(pt)
        H = np.zeros((len(t), CTX, HIST_C), np.float32)
        idx = t[:, None] - CTX + np.arange(CTX)[None, :]
        for ci in range(8):
            vals = (feat[idx, pt[:, None], ci] - mean[ci]) / std[ci]
            H[:, :, ci] = np.nan_to_num(vals, 0.0)
        H[:, :, 8] = CALS[idx]; H[:, :, 9] = CALC[idx]
        H[:, :, 10] = HRS[idx]; H[:, :, 11] = HRC[idx]
        return H
    return build_hist

def make_build_aux(ax):
    'Make build aux.'
    p, doy, hour, _u, _v, _true, SLOW11 = (ax["p"], ax["doy"], ax["hour"], ax["_u"],
                                           ax["_v"], ax["_true"], ax["SLOW11"])
    def build_aux(t, pt):
        lo = max(0, int(t.min()) - CTX); j1 = int(t.max()) + 1
        win = {"doy": doy[lo:j1], "hour": hour[lo:j1], "u": _u[lo:j1], "v": _v[lo:j1],
               "true": {k: vv[lo:j1] for k, vv in _true.items()}}
        F = p.build_feats(win, 0, "h10")
        F10 = F[t - lo, pt, :]
        del F; gc.collect()
        return np.concatenate([F10, SLOW11[t]], axis=1)
    def build_aux_chunked(t, pt):
        F10 = chunked_build_h10(p, doy, hour, _u, _v, _true, t, pt, CTX=CTX)
        return np.concatenate([F10, SLOW11[t]], axis=1).astype(np.float32)
    return build_aux, build_aux_chunked

def make_tgtfeat(ax, leads):
    'Make tgtfeat.'
    M0S, M0C, CALS, CALC = ax["M0S"], ax["M0C"], ax["CALS"], ax["CALC"]
    def tgtfeat(t, pt):
        cols = []
        for L in leads:
            cols += [M0S[t + L, pt], M0C[t + L, pt], CALS[t + L], CALC[t + L]]
        return np.stack(cols, axis=1).astype(np.float32)
    return tgtfeat

def make_targets(ax, leads):
    feat = ax["feat"]
    def targets(t, pt):
        y = np.zeros((len(t), len(leads), 2), np.float32)
        for li, L in enumerate(leads):
            y[:, li, :] = np.asarray(feat[t + L, pt, 0:2])
        return np.nan_to_num(y).reshape(len(t), -1)
    return targets


class TxRNN(nn.Module):
    'TxRNN.'
    def __init__(self, kind, tgt_dim, out_dim):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(HIST_C, 128, num_layers=2,
                                                           batch_first=True, dropout=0.1)
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128 + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def forward(self, h, aux, pt, tf):
        ho, _ = self.rnn(h)
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([ho[:, -1], z, tf], dim=1))

class TxITransformer(nn.Module):
    'TxITransformer.'








    def __init__(self, tgt_dim, out_dim, d_model=128, n_heads=4, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.var_proj = nn.Linear(CTX, d_model)          
        self.pos = nn.Parameter(torch.randn(1, HIST_C, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model*2, dropout=0.1,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(HIST_C * d_model + 128 + tgt_dim, 256), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(256, out_dim))
    def forward(self, h, aux, pt, tf):
        
        tok = self.var_proj(h.transpose(1, 2)) + self.pos   # (B,12,d)
        z = self.enc(tok)                                    # (B,12,d)
        flat = z.reshape(z.size(0), -1)                      
        a = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([flat, a, tf], dim=1))

class Chomp1d(nn.Module):
    def __init__(self, ch): super().__init__(); self.ch = ch
    def forward(self, x): return x[:, :, :-self.ch] if self.ch > 0 else x

class TCNBlock(nn.Module):
    'TCNBlock.'
    def __init__(self, cin, cout, dil):
        super().__init__()
        pad = (5 - 1) * dil
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, 5, dilation=dil, padding=pad),
            nn.ReLU(), Chomp1d(pad),
            nn.Conv1d(cout, cout, 5, dilation=dil, padding=pad),
            nn.ReLU(), Chomp1d(pad))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x): return self.net(x) + self.skip(x)

class TxTCN(nn.Module):
    'TxTCN.'

    def __init__(self, tgt_dim, out_dim):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.tcn = nn.Sequential(
            TCNBlock(HIST_C, 128, 1), TCNBlock(128, 128, 2),
            TCNBlock(128, 128, 4), TCNBlock(128, 128, 8))
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128 + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def forward(self, h, aux, pt, tf):
        x = h.transpose(1, 2)          # (B,12,168)
        y = self.tcn(x)                
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([y[:, :, -1], z, tf], dim=1))

class RevIN(nn.Module):
    'RevIN.'
    def __init__(self, n_chan, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps; self.affine = affine; self.subtract = 1
        if affine:
            self.affine_w = nn.Parameter(torch.ones(1, 1, n_chan))
            self.affine_b = nn.Parameter(torch.zeros(1, 1, n_chan))
    def forward(self, x):   
        self.mu = x.mean(1, keepdim=True) if self.subtract else torch.zeros_like(x[:, :1])
        self.sd = (x - self.mu).std(1, keepdim=True)
        y = (x - self.mu) / (self.sd + self.eps)
        if self.affine: y = y * self.affine_w + self.affine_b
        return y

class TxPatchTST(nn.Module):
    'TxPatchTST.'




    def __init__(self, tgt_dim, out_dim, d_model=128, n_heads=4, n_layers=2,
                 patch_len=16, stride=8):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patch = (CTX - patch_len) // stride + 1     # 21
        self.revin = RevIN(HIST_C)
        self.patch_embed = nn.Linear(patch_len, d_model)   
        self.pos = nn.Parameter(torch.randn(1, self.n_patch, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout=0.1,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.emb = nn.Embedding(563, 16)
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(HIST_C * self.n_patch * d_model + 128 + tgt_dim, 256),
                                  nn.GELU(), nn.Dropout(0.1), nn.Linear(256, out_dim))
    def forward(self, h, aux, pt, tf):
        B = h.size(0)
        y = self.revin(h)                                    # (B,168,12)
        p = y.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B,21,12,16)
        p = p.permute(0, 2, 1, 3).reshape(B * HIST_C, self.n_patch, self.patch_len)
        tok = self.patch_embed(p) + self.pos                
        z = self.enc(tok)                                    # (B*12,21,d)
        flat = z.reshape(B, -1)                              # (B,12*21*d)
        a = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([flat, a, tf], dim=1))


class TxBiLSTM(nn.Module):
    'TxBiLSTM.'
    def __init__(self, tgt_dim, out_dim):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.lstm = nn.LSTM(HIST_C, 128, num_layers=2, batch_first=True, dropout=0.1, bidirectional=True)
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256 + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def forward(self, h, aux, pt, tf):
        ho, _ = self.lstm(h)
        feat = torch.cat([ho[:, -1, :128], ho[:, 0, 128:]], dim=1)
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([feat, z, tf], dim=1))

class TxDLinear(nn.Module):
    'TxDLinear.'
    def __init__(self, tgt_dim, out_dim):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.seq_len = CTX
        self.Linear_Trend = nn.Parameter(torch.randn(CTX, HIST_C))
        self.Linear_Seasonal = nn.Parameter(torch.randn(CTX, HIST_C))
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(HIST_C + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def forward(self, h, aux, pt, tf):
        trend = torch.nn.functional.avg_pool1d(h.permute(0,2,1), kernel_size=25, stride=1, padding=12).permute(0,2,1)
        seasonal = h - trend
        out = torch.einsum('btc,tc->bc', seasonal, self.Linear_Seasonal)
        out = out + torch.einsum('btc,tc->bc', trend, self.Linear_Trend)
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([out, z, tf], dim=1))


class AutoCorrelation(nn.Module):
    'AutoCorrelation.'

    def __init__(self, mask_flag=True, factor=1, scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def time_delay_agg_full(self, value, corr):
        'Time delay agg full.'
        # value: (B, head, channel, length)
        # corr: (B, head, channel, length)
        B, H, D, L = value.shape
        # top_k = factor * log(L)
        top_k = int(self.factor * math.log(L))
        mean_value = value.mean(dim=-1, keepdim=True)
        std_value = value.std(dim=-1, keepdim=True)
        
        weights = (corr - corr.mean(dim=-1, keepdim=True)) / (corr.std(dim=-1, keepdim=True) + 1e-8)
        index = weights.topk(top_k, dim=-1, largest=True)[1]  # (B,H,D,top_k)
        
        tmp_corr = torch.softmax(weights, dim=-1)  
        tmp_value = value
        
        delays_agg = torch.zeros_like(value).float()
        for i in range(top_k):
            delay = index[..., i].unsqueeze(-1)  # (B,H,D,1)
            
            tmp_weight = torch.gather(tmp_corr, dim=-1, index=delay)  # (B,H,D,1)
            # roll value by delay
            tmp_delay_value = torch.gather(tmp_value, dim=-1, index=delay)  # (B,H,D,1)
            
            delays_agg = delays_agg + tmp_weight * tmp_delay_value
        return delays_agg + mean_value

    def time_delay_agg_inference(self, value, corr):
        'Time delay agg inference.'
        B, H, D, L = value.shape
        top_k = int(self.factor * math.log(L))
        mean_value = value.mean(dim=-1, keepdim=True)
        std_value = value.std(dim=-1, keepdim=True)
        weights = (corr - corr.mean(dim=-1, keepdim=True)) / (corr.std(dim=-1, keepdim=True) + 1e-8)
        index = weights.topk(top_k, dim=-1)[1]
        tmp_corr = torch.softmax(weights, dim=-1)
        tmp_value = value
        delays_agg = torch.zeros_like(value).float()
        for i in range(top_k):
            delay = index[..., i].unsqueeze(-1)
            tmp_weight = torch.gather(tmp_corr, dim=-1, index=delay)
            tmp_delay_value = torch.gather(tmp_value, dim=-1, index=delay)
            delays_agg = delays_agg + tmp_weight * tmp_delay_value
        return delays_agg + mean_value

    def forward(self, queries, keys, values):
        # queries/keys/values: (B, L, H, E)
        B, L, H, E = queries.shape
        V = values.permute(0, 2, 3, 1)  
        # FFT
        Q_fft = torch.fft.rfft(queries.permute(0,2,3,1), dim=-1)  # (B,H,E,L//2+1)
        K_fft = torch.fft.rfft(keys.permute(0,2,3,1), dim=-1)
        
        S = (Q_fft * torch.conj(K_fft))  # (B,H,E,L//2+1)
        
        corr = torch.fft.irfft(S, n=L, dim=-1)  
        if self.training:
            V = self.time_delay_agg_full(V, corr)
        else:
            V = self.time_delay_agg_inference(V, corr)
        return V.permute(0, 3, 1, 2), None  # (B,L,H,E)

# ===== TxAutoformer v2 =====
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
        corr_out, _ = self.autocorr(Q, K, V)  
        corr_out = corr_out.squeeze(2)  
        x = self.norm1(x + corr_out)
        x = self.norm2(x + self.ff(x))
        trend_feat = self.trend_proj(trend[:, -1])
        z = self.aux(aux)
        return self.head(torch.cat([x[:, -1] + trend_feat, z, tf], dim=1))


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
        amplitudes = x_freq.abs().mean(dim=(0,2)).clone()
        amplitudes[0] = 0  # DC is not an oscillation frequency.
        frequency_bin = max(1, int(torch.argmax(amplitudes).item()))
        period = max(1, T // frequency_bin)  # frequency index -> samples per period.
        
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


class TxConvLSTM(nn.Module):
    'TxConvLSTM.'


    def __init__(self, tgt_dim, out_dim, d_model=64):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.d_model = d_model
        self.input_proj = nn.Conv1d(HIST_C, d_model, 3, padding=1)
        self.conv_gates = nn.Conv1d(d_model*2, d_model*4, 3, padding=1)
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(d_model + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def forward(self, h, aux, pt, tf):
        B, T, C = h.shape
        x = self.input_proj(h.permute(0, 2, 1))  # (B,d,T)
        hc = (torch.zeros_like(x), torch.zeros_like(x))
        for _ in range(2):
            combined = torch.cat([x, hc[0]], dim=1)
            gates = self.conv_gates(combined)
            i, f, o, g = gates.chunk(4, dim=1)
            i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
            c_new = f * hc[1] + i * g
            h_new = o * torch.tanh(c_new)
            hc = (h_new, c_new)
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([hc[0][:, :, -1], z, tf], dim=1))


class TxSpatialConvLSTM(nn.Module):
    'TxSpatialConvLSTM.'


    PATCH = 7; HALF = 3
    def __init__(self, tgt_dim, out_dim, d_model=32, aux_dim=None):
        super().__init__()
        aux_dim = aux_dim or AUX_DIM
        self.emb = nn.Embedding(563, 16)
        self.d_model = d_model
        self.input_proj = nn.Conv2d(8, d_model, 1)
        self.conv_gates = nn.Conv2d(d_model*2, d_model*4, 3, padding=1)
        self.aux = nn.Sequential(nn.Linear(aux_dim, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(d_model + 128 + tgt_dim, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))
    def _step(self, x, state):
        h, c = state
        gates = self.conv_gates(torch.cat([x, h], dim=1))
        i, f, o, g = gates.chunk(4, dim=1)
        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c_new = f*c + i*g
        return o*torch.tanh(c_new), c_new
    def forward(self, h_patch, aux, pt, tf):
        B, T_, P1, P2, C = h_patch.shape
        hc = None
        for t in range(0, T_):   
            x_proj = self.input_proj(h_patch[:, t, :, :, :].permute(0, 3, 1, 2))
            if hc is None:
                hc = (torch.zeros_like(x_proj), torch.zeros_like(x_proj))
            hc = self._step(x_proj, hc)
        z = self.aux(aux)
        return self.head(torch.cat([hc[0][:, :, self.HALF, self.HALF], z, tf], dim=1))



_GRID_MAP = None
def _load_grid_map():
    global _GRID_MAP
    if _GRID_MAP is not None: return _GRID_MAP
    import numpy as _np
    gm = _np.load(os.path.join(D, "grid_mapping.npz"))
    _GRID_MAP = {
        "H": int(gm["H"]), "W": int(gm["W"]),
        "pt_to_row": torch.tensor(gm["pt_to_row"], dtype=torch.long),
        "pt_to_col": torch.tensor(gm["pt_to_col"], dtype=torch.long),
        "ocean": gm["ocean"]}
    return _GRID_MAP

def scatter_to_grid(pts):
    'Scatter to grid.'
    gm = _load_grid_map()
    B, T, _, C = pts.shape
    grid = torch.zeros(B, T, gm["H"], gm["W"], C, dtype=pts.dtype, device=pts.device)
    grid[:, :, gm["pt_to_row"], gm["pt_to_col"], :] = pts
    return grid

def gather_from_grid(grid):
    """(B,T,21,41,C)→(B,T,563,C)"""
    gm = _load_grid_map()
    return grid[:, :, gm["pt_to_row"], gm["pt_to_col"], :]

def build_model(model_kind, tgt_dim, out_dim):
    'Build model.'

    if model_kind == "itrans":
        return TxITransformer(tgt_dim, out_dim)
    if model_kind == "patchtst":
        return TxPatchTST(tgt_dim, out_dim)
    if model_kind == "bilstm":
        return TxBiLSTM(tgt_dim, out_dim)
    if model_kind == "autoformer":
        return TxAutoformer(tgt_dim, out_dim)
    if model_kind == "convlstm":
        return TxConvLSTM(tgt_dim, out_dim)
    if model_kind == "timesnet":
        return TxTimesNet(tgt_dim, out_dim)
    if model_kind == "dlinear":
        return TxDLinear(tgt_dim, out_dim)
    if model_kind == "tcn":
        return TxTCN(tgt_dim, out_dim)
    return TxRNN(model_kind, tgt_dim, out_dim)   # lstm/gru

def make_trainer(ax, leads, model_kind, seed, log, steps_total, val_every,
                 val_group=None, batch=128, run_tag=None, resume=None):
    'Make trainer.'








    import time, copy, random
    from _val_lists import load_list
    assert val_group in ("short", "long", "180d"), 'Specify a group for the fixed validation list.'
    assert run_tag, 'Specify run_tag for the recovery checkpoint filename.'
    REC = os.path.join(D, f"{run_tag}_recovery.pt")
    REC_PREV = os.path.join(D, f"{run_tag}_recovery_prev.pt")
    BESTF = os.path.join(D, f"{run_tag}_best_tmp.pt")

    def atomic_save(obj, path):
        tmp = path + ".wtmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    T, n, tr_hi, te_lo = ax["T"], ax["n"], ax["tr_hi"], ax["te_lo"]
    maxL = max(leads)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std = channel_stats(ax)
    build_hist = make_build_hist(ax, mean, std)
    build_aux, build_aux_chunked = make_build_aux(ax)
    tgtfeat = make_tgtfeat(ax, leads)
    targets = make_targets(ax, leads)
    tlo = 168
    thi = tr_hi - maxL - 1
    tgt_dim = len(leads) * 4
    out_dim = len(leads) * 2

    vz, vmeta = load_list(val_group)
    va, vp, vok = vz["issue_idx"], vz["grid_id"], vz["valid"]
    vH = build_hist(va, vp)
    vA = build_aux_chunked(va.astype(np.int64), vp)
    vTF = tgtfeat(va.astype(np.int64), vp)
    v_ok_final = vok & np.isfinite(vA).all(axis=1) & np.isfinite(vTF).all(axis=1)
    vY = torch.tensor(targets(va[v_ok_final], vp[v_ok_final]), device=DEV)
    log(f"Fixed validation list [{val_group}] digest={vmeta['digest']} valid{int(v_ok_final.sum())}/{len(va)} "
        f"window:{vmeta['window']}(independent RNG={vmeta['val_rng']},shared within the group)")

    mdl = build_model(model_kind, tgt_dim, out_dim).to(DEV)
    if model_kind in ("itrans", "patchtst", "autoformer", "timesnet"):
        lr, B = 5e-4, 96
    else:
        lr, B = 1e-3, batch
    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    lossf = nn.MSELoss()
    log(f"parameter count: {sum(p_.numel() for p_ in mdl.parameters()):,} lr={lr} batch={B}")
    log(f"Trainingissue[{tlo},{thi}] target conditions{tgt_dim}output dimensions{out_dim}dimensions | : {NORM_SPEC}")

    
    start_step = 1
    best_loss = 1e9; best_state = None; best_step = None; last_loss = None
    resumed = False
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=DEV, weights_only=False)  
        mdl.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"] + 1
        best_loss = ck["best_loss"]; best_step = ck["best_step"]
        best_state = {k: v.cpu() for k, v in ck["model_best"].items()}
        last_loss = ck.get("last_loss")
        random.setstate(ck["rng_py"])
        np.random.set_state(ck["rng_np"])
        rng.bit_generator.state = ck["rng_gen"]
        torch.set_rng_state(ck["torch_cpu"].cpu())
        if torch.cuda.is_available() and ck.get("torch_cuda") is not None:
            try: torch.cuda.set_rng_state_all([s.cpu() for s in ck["torch_cuda"]])
            except Exception: pass
        resumed = True
        log(f"Resume at step={ck['step']} best@{best_step}={best_loss:.4f} (all state restored for resuming training)")

    def label_ok(t, pt):
        m = np.ones(len(t), bool)
        for L in leads:
            s = ax["feat"][t + L, pt, 0]; c = ax["feat"][t + L, pt, 1]
            m &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
        return m

    def sample(Bsz):
        for _ in range(30):
            anchor = rng.integers(tlo + 72, thi - 72)
            t = anchor + rng.integers(-72, 73, size=Bsz * 2)
            t = np.clip(t, tlo, thi)
            pt = rng.integers(0, n, size=Bsz * 2)
            H = build_hist(t, pt); A = build_aux(t, pt); TF = tgtfeat(t, pt)
            ok = (np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1)
                  & label_ok(t, pt))
            if ok.sum() >= Bsz:
                return (H[ok][:Bsz].astype(np.float32), A[ok][:Bsz].astype(np.float32),
                        pt[ok][:Bsz], t[ok][:Bsz], TF[ok][:Bsz])
        raise RuntimeError('Sampling failed')

    
    _pc = time.perf_counter
    _tseg = {"data": 0.0, "fwd_bwd": 0.0, "val": 0.0, "save": 0.0, "steps_timed": 0,
             "t_wall_loop": 0.0}
    _t_wall0 = _pc()

    for step in range(start_step, steps_total + 1):
        _t0 = _pc()
        H, A, pt, t, TF = sample(B)
        yt = torch.tensor(targets(t, pt), device=DEV)
        if DEV == "cuda":
            torch.cuda.synchronize()
        _t1 = _pc(); _tseg["data"] += _t1 - _t0
        opt.zero_grad()
        loss = lossf(mdl(torch.tensor(H, device=DEV), torch.tensor(A, device=DEV),
                         torch.tensor(pt, dtype=torch.long, device=DEV),
                         torch.tensor(TF, device=DEV)), yt)
        loss.backward()
        if not torch.isfinite(loss):
            log(f"  STOP: step={step} loss nonfinite"); import sys as _s; _s.exit(9)
        if not all(torch.isfinite(p.grad).all() if p.grad is not None else True for p in mdl.parameters()):
            log(f"  STOP: step={step} grad nonfinite"); import sys as _s; _s.exit(9)
        if model_kind == "itrans":
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        if DEV == "cuda":
            torch.cuda.synchronize()
        _t2 = _pc(); _tseg["fwd_bwd"] += _t2 - _t1; _tseg["steps_timed"] += 1
        if os.environ.get("DIGEST_LOG"):
            import hashlib as _hl
            _rs = torch.get_rng_state()
            _wd = sum(float(v.abs().sum()) for v in mdl.state_dict().values() if v.is_floating_point())
            with open(os.environ["DIGEST_LOG"], "a", encoding="utf-8") as _df:
                _df.write(f"{step}|keys={t[:3].tolist()},{pt[:3].tolist()}|train={mdl.training}"
                          f"|rng={_hl.md5(_rs.numpy().tobytes()).hexdigest()[:10]}"
                          f"|wsum={_wd:.8f}|loss={loss.item():.8f}\n")
        if step % val_every == 0 or step == steps_total:
            _tv0 = _pc()
            mdl.eval()
            with torch.no_grad():
                vl = float(lossf(mdl(torch.tensor(vH[v_ok_final], device=DEV),
                                     torch.tensor(vA[v_ok_final], device=DEV),
                                     torch.tensor(vp[v_ok_final], dtype=torch.long, device=DEV),
                                     torch.tensor(vTF[v_ok_final], device=DEV)), vY))
            mdl.train()
            if DEV == "cuda":
                torch.cuda.synchronize()
            _ts0 = _pc(); _tseg["val"] += _ts0 - _tv0
            last_loss = vl
            if vl < best_loss:
                best_loss = vl; best_step = step
                best_state = copy.deepcopy(mdl.state_dict())
                atomic_save(best_state, BESTF)          
            if os.path.exists(REC):
                try: os.replace(REC, REC_PREV)
                except OSError: pass
            atomic_save({
                "model": mdl.state_dict(), "optimizer": opt.state_dict(),
                "step": step, "best_step": best_step, "best_loss": best_loss,
                "last_loss": last_loss,
                "model_best": best_state if best_state is not None else mdl.state_dict(),
                "selection_rule": "best_on_fixed_val_list",
                "val_digest": vmeta["digest"], "norm_spec": NORM_SPEC,
                "run_tag": run_tag, "steps_total": steps_total,
                "rng_py": random.getstate(), "rng_np": np.random.get_state(),
                "rng_gen": rng.bit_generator.state,
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }, REC)
            _tseg["save"] += _pc() - _ts0
            log(f"  [{model_kind} s{seed}] {step}/{steps_total} train {loss.item():.4f} "
                f"val {vl:.4f} best {best_loss:.4f}@{best_step} [recovery saved at{step}]")
        if os.environ.get("HARD_STOP_AT") and step >= int(os.environ["HARD_STOP_AT"]):
            log(f"✋ Controlled stop at step={step}(Recovery checkpoint saved and retained)")
            import sys as _sys
            _sys.exit(9)
    last_state = copy.deepcopy(mdl.state_dict())
    if best_state is None:
        best_state, best_loss, best_step = last_state, last_loss, steps_total
    mdl.load_state_dict(best_state)
    
    _tseg["t_wall_loop"] = _pc() - _t_wall0
    _tseg["other"] = round(max(0.0, _tseg["t_wall_loop"] - _tseg["data"]
                               - _tseg["fwd_bwd"] - _tseg["val"] - _tseg["save"]), 3)
    for k in ("data", "fwd_bwd", "val", "save", "t_wall_loop"):
        _tseg[k] = round(_tseg[k], 3)
    _tseg["run_tag"] = run_tag; _tseg["model_kind"] = model_kind; _tseg["seed"] = seed
    _tseg["steps_total"] = steps_total; _tseg["resumed_from_step"] = start_step - 1
    _tseg["DEV"] = DEV
    try:
        json.dump(_tseg, open(os.path.join(WD, "e1_results", f"{run_tag}_timing.json"),
                              "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception:
        pass
    
    
    return {"model_best": mdl, "best_state": {k: v.cpu() for k, v in best_state.items()},
            "last_state": {k: v.cpu() for k, v in last_state.items()},
            "best_loss": best_loss, "best_step": best_step, "last_loss": last_loss,
            "val_digest": vmeta["digest"], "n_val": int(v_ok_final.sum()), "DEV": DEV,
            "timing": _tseg,
            "resumed_from": resume if resumed else None}
