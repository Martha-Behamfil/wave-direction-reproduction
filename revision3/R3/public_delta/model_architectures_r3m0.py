"""Standalone architecture definitions for the same-version-M0 short-lead checkpoints.

The seven networks below are the DLinear, PatchTST, BiLSTM, LSTM, GRU, iTransformer and TCN
baselines re-trained under the persistence-residual short-lead target with every M0-derived
input taken from the 2001-2023 M0 table (protocols ``r3_m0matched12_v1`` for DLinear / PatchTST /
BiLSTM / LSTM and ``r3_m0matched9_v1`` for GRU / iTransformer / TCN).  The definitions were
copied from the experiment's shared model file without changing any mathematical operation, so
that a checkpoint saved as a plain ``state_dict`` loads with ``strict=True`` and reproduces the
original inference bit for bit on the same device and library versions.  The definitions of the
three networks of the earlier nine-checkpoint bundle are unchanged; four networks were added.

Inputs of every network (batch size B):
    h    float32 (B, 168, 12)  standardised 168 h history (8 data channels + 4 calendar channels)
    aux  float32 (B, 358)      347 cached features + 11 slow-varying features; columns 279-302
                              (0-based) are the EOF coefficients of the M0-relative direction
                              anomalies and come from the 2001-2023 M0 table in these protocols
    pt   int64   (B,)          ocean grid-point id in [0, 562]
    tf   float32 (B, 28)       4 target-time conditioners per lead (M0 sin, M0 cos, calendar sin,
                              calendar cos); M0 from the 2001-2023 table in these protocols
Output:
    float32 (B, 14) = 7 leads x (sin, cos) of the angular departure from the issue-time
    direction.  Decoding: angle = wrap360(anchor + atan2(sin, cos)).
"""
import torch
import torch.nn as nn

CTX = 168          # history length (hours)
HIST_C = 12        # history channels
AUX_DIM = 347 + 11  # auxiliary features fed to the model (the 16-d grid embedding is appended inside)


class TxRNN(nn.Module):
    """Two-layer LSTM or GRU along the true time axis; last hidden state is fused with the auxiliary branch."""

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
    """iTransformer-structure task adaptation: one token per variable (Linear(168 -> d) on the whole
    history), post-LN encoder (2 layers, 128 d, 4 heads, GELU), flattened tokens fused with the
    auxiliary branch and the target conditioners.  A learnable position parameter is added to the
    variable tokens (the official iTransformer has none); this follows the original class."""

    def __init__(self, tgt_dim, out_dim, d_model=128, n_heads=4, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(563, 16)
        self.var_proj = nn.Linear(CTX, d_model)          # each variable's full history L=168 -> d
        self.pos = nn.Parameter(torch.randn(1, HIST_C, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model*2, dropout=0.1,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.aux = nn.Sequential(nn.Linear(AUX_DIM + 16, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(HIST_C * d_model + 128 + tgt_dim, 256), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(256, out_dim))

    def forward(self, h, aux, pt, tf):
        # h: (B,168,12) -> per-variable sequences: (B,12,168) -> tokens
        tok = self.var_proj(h.transpose(1, 2)) + self.pos   # (B,12,d)
        z = self.enc(tok)                                    # (B,12,d)
        flat = z.reshape(z.size(0), -1)                      # flatten
        a = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([flat, a, tf], dim=1))


class Chomp1d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.ch = ch

    def forward(self, x):
        return x[:, :, :-self.ch] if self.ch > 0 else x


class TCNBlock(nn.Module):
    """Residual block: causal dilated convolution (kernel 5) + chomp, 1x1 skip projection."""

    def __init__(self, cin, cout, dil):
        super().__init__()
        pad = (5 - 1) * dil
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, 5, dilation=dil, padding=pad),
            nn.ReLU(), Chomp1d(pad),
            nn.Conv1d(cout, cout, 5, dilation=dil, padding=pad),
            nn.ReLU(), Chomp1d(pad))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class TxTCN(nn.Module):
    """Temporal convolutional network on the time axis: 4 blocks with dilations 1, 2, 4, 8 (kernel 5)."""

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
        x = h.transpose(1, 2)          # (B, 12, 168)
        y = self.tcn(x)                # (B, 128, 168)
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([y[:, :, -1], z, tf], dim=1))


class RevIN(nn.Module):
    """Reversible instance normalisation (official PatchTST default revin=1, affine=1, subtract=1)."""

    def __init__(self, n_chan, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        self.subtract = 1
        if affine:
            self.affine_w = nn.Parameter(torch.ones(1, 1, n_chan))
            self.affine_b = nn.Parameter(torch.zeros(1, 1, n_chan))

    def forward(self, x):   # (B, L, C) normalised along the time axis
        self.mu = x.mean(1, keepdim=True) if self.subtract else torch.zeros_like(x[:, :1])
        self.sd = (x - self.mu).std(1, keepdim=True)
        y = (x - self.mu) / (self.sd + self.eps)
        if self.affine:
            y = y * self.affine_w + self.affine_b
        return y


class TxPatchTST(nn.Module):
    """Official-structure PatchTST adaptation (patches along the time axis + channel independence +
    shared backbone + RevIN).  [B,168,12] -> RevIN -> unfold (patch_len=16, stride=8, 20 patches per
    channel) -> channel independence (B*12, 20, 16) -> shared patch embedding Linear(16, d) + position
    -> 2-layer encoder -> (B, 12*20*d) -> head (+ auxiliary branch + conditioners).  The output head
    is adapted to the sin/cos direction task."""

    def __init__(self, tgt_dim, out_dim, d_model=128, n_heads=4, n_layers=2,
                 patch_len=16, stride=8):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patch = (CTX - patch_len) // stride + 1
        self.revin = RevIN(HIST_C)
        self.patch_embed = nn.Linear(patch_len, d_model)   # channel-independent, shared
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
        p = y.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B,20,12,16)
        p = p.permute(0, 2, 1, 3).reshape(B * HIST_C, self.n_patch, self.patch_len)
        tok = self.patch_embed(p) + self.pos                # shared backbone (channel-independent)
        z = self.enc(tok)                                    # (B*12,20,d)
        flat = z.reshape(B, -1)                              # (B,12*20*d)
        a = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([flat, a, tf], dim=1))


class TxBiLSTM(nn.Module):
    """BiLSTM along the true time axis: [B,168,12] -> bidirectional LSTM -> forward last step + backward
    first step concatenated -> head."""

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
    """DLinear (Zeng et al. 2023): the history is decomposed into a trend (moving average) and a
    seasonal part (residual); each is mapped by its own linear layer."""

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
        trend = torch.nn.functional.avg_pool1d(h.permute(0, 2, 1), kernel_size=25, stride=1, padding=12).permute(0, 2, 1)
        seasonal = h - trend
        out = torch.einsum('btc,tc->bc', seasonal, self.Linear_Seasonal)
        out = out + torch.einsum('btc,tc->bc', trend, self.Linear_Trend)
        z = self.aux(torch.cat([aux, self.emb(pt)], dim=1))
        return self.head(torch.cat([out, z, tf], dim=1))


EXPECTED_PARAMS = {"dlinear": 84478, "patchtst": 8234838, "bilstm": 652350, "lstm": 300094,
                   "gru": 248894, "itrans": 782142, "tcn": 679102}


def build_model(kind, tgt_dim=28, out_dim=14):
    """Return an untrained network for kind in {'dlinear', 'patchtst', 'bilstm', 'lstm', 'gru', 'itrans', 'tcn'}."""
    if kind == "tcn":
        return TxTCN(tgt_dim, out_dim)
    if kind == "itrans":
        return TxITransformer(tgt_dim, out_dim)
    if kind == "gru":
        return TxRNN("gru", tgt_dim, out_dim)
    if kind == "lstm":
        return TxRNN("lstm", tgt_dim, out_dim)
    if kind == "dlinear":
        return TxDLinear(tgt_dim, out_dim)
    if kind == "patchtst":
        return TxPatchTST(tgt_dim, out_dim)
    if kind == "bilstm":
        return TxBiLSTM(tgt_dim, out_dim)
    raise ValueError("unknown architecture kind: %r" % (kind,))
