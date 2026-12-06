# -*- coding: utf-8 -*-
'R2 target.'











import numpy as np
import torch

MODES = ("direct", "residual_m0")

def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0

def make_m0_deg(ax):
    'Make m0 deg.'
    M0S, M0C = ax["M0S"], ax["M0C"]
    def m0_deg(row, pt):
        row = np.asarray(row); pt = np.asarray(pt)
        return np.degrees(np.arctan2(M0S[row, pt].astype(np.float64), M0C[row, pt].astype(np.float64))) % 360.0
    return m0_deg

def true_deg_from_sc(sc):
    sc = np.asarray(sc, dtype=np.float64)
    return np.degrees(np.arctan2(sc[..., 0], sc[..., 1]))

def make_targets_r2(ax, leads, target_mode, m0_deg):
    assert target_mode in MODES, target_mode
    feat = ax["feat"]
    def targets(t, pt):
        t = np.asarray(t); pt = np.asarray(pt)
        y = np.zeros((len(t), len(leads), 2), np.float32)
        for li, L in enumerate(leads):
            sc = np.asarray(feat[t + L, pt, 0:2], dtype=np.float32)
            if target_mode == "direct":
                y[:, li, :] = sc
            else:
                d = np.deg2rad(wrap180(true_deg_from_sc(sc) - m0_deg(t + L, pt))).astype(np.float32)
                y[:, li, 0] = np.sin(d); y[:, li, 1] = np.cos(d)
        return np.nan_to_num(y).reshape(len(t), -1)
    return targets

def decode_deg_np(out, m0_deg, target_mode):
    'Decode deg np.'
    out = np.asarray(out, dtype=np.float64)
    ang = np.degrees(np.arctan2(out[..., 0], out[..., 1]))
    if target_mode == "direct":
        return ang % 360.0
    return (np.asarray(m0_deg, dtype=np.float64) + ang) % 360.0

def decode_deg_torch(out, m0_deg, target_mode):
    ang = torch.rad2deg(torch.atan2(out[..., 0], out[..., 1]))
    if target_mode == "direct":
        return ang % 360.0
    return (m0_deg + ang) % 360.0

def abs_sc_torch(out, m0_deg, target_mode):
    'Abs sc torch.'
    if target_mode == "direct":
        return out
    a = torch.deg2rad(m0_deg) + torch.atan2(out[..., 0], out[..., 1])
    return torch.stack([torch.sin(a), torch.cos(a)], dim=-1)

def circ_err(a, b):
    return torch.abs((a - b + 180.0) % 360.0 - 180.0)
