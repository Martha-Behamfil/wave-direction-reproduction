"""Standalone architecture definitions for the nine same-version-M0 short-lead checkpoints.

The three networks below are the GRU, iTransformer and TCN baselines re-trained under the
protocol ``r3_m0matched9_v1`` (persistence-residual short-lead target, identical to
``r3short_respersist_v1`` / ``r2short_respersist_v1`` except that every M0-derived input uses
the 2001-2023 M0 table).  The definitions were copied from the experiment's shared model file
without changing any mathematical operation, so that a checkpoint saved as a plain
``state_dict`` loads with ``strict=True`` and reproduces the original inference bit for bit on
the same device and library versions.

Inputs of every network (batch size B):
    h    float32 (B, 168, 12)  standardised 168 h history (8 data channels + 4 calendar channels)
    aux  float32 (B, 358)      347 cached features + 11 slow-varying features; columns 279-302
                              (0-based) are the EOF coefficients of the M0-relative direction
                              anomalies and come from the 2001-2023 M0 table in this protocol
    pt   int64   (B,)          ocean grid-point id in [0, 562]
    tf   float32 (B, 28)       4 target-time conditioners per lead (M0 sin, M0 cos, calendar sin,
                              calendar cos); M0 from the 2001-2023 table in this protocol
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


EXPECTED_PARAMS = {"gru": 248894, "itrans": 782142, "tcn": 679102}


def build_model(kind, tgt_dim=28, out_dim=14):
    """Return an untrained network for kind in {'gru', 'itrans', 'tcn'}."""
    if kind == "tcn":
        return TxTCN(tgt_dim, out_dim)
    if kind == "itrans":
        return TxITransformer(tgt_dim, out_dim)
    if kind == "gru":
        return TxRNN("gru", tgt_dim, out_dim)
    raise ValueError("unknown architecture kind: %r" % (kind,))
