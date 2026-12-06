import math
import torch
import torch.nn as nn

CTX = 168
HIST_C = 12
AUX_DIM = 358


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
        return V.permute(0, 3, 1, 2), None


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
    return TxRNN(model_kind, tgt_dim, out_dim)
