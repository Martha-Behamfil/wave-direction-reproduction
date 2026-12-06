# -*- coding: utf-8 -*-
'Grid map.'
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, 'local_inputs/P074/src')
from predictor import Predictor
import numpy as np

p = Predictor()
H, W = p.lat.shape[0], p.lon.shape[0]  # 21, 41




pt_to_row = np.round((1 - p.latn) * (H - 1)).astype(int)
pt_to_col = np.round(p.lonn * (W - 1)).astype(int)

# Validation
lat_recovered = p.lat[pt_to_row]
lon_recovered = p.lon[pt_to_col]

lat_from_norm = p.latn * (p.lat.max() - p.lat.min()) + p.lat.min()
lon_from_norm = p.lonn * (p.lon.max() - p.lon.min()) + p.lon.min()

print(f"H={H}, W={W}")
print(f"rowrange: [{pt_to_row.min()}, {pt_to_row.max()}]")
print(f"colrange: [{pt_to_col.min()}, {pt_to_col.max()}]")
print(f"lat vs p.lat[row]: max|Δ|={np.abs(lat_from_norm - lat_recovered).max():.6f}")
print(f"lon vs p.lon[col]: max|Δ|={np.abs(lon_from_norm - lon_recovered).max():.6f}")


oc = p.ocean
is_ocean = oc[pt_to_row, pt_to_col]
print(f" 563 (row,col) ocean: {is_ocean.all()}")


pairs = set(zip(pt_to_row.tolist(), pt_to_col.tolist()))
print(f"(row,col) : {len(pairs)} (expected=563)")


import torch
pt_to_row_t = torch.tensor(pt_to_row, dtype=torch.long)
pt_to_col_t = torch.tensor(pt_to_col, dtype=torch.long)

def scatter(pts, fill=0.0):
    """(B,T,563,C)→(B,T,H,W,C)"""
    B, T, _, C = pts.shape
    grid = torch.full((B, T, H, W, C), fill, dtype=pts.dtype)
    grid[:, :, pt_to_row_t, pt_to_col_t, :] = pts
    return grid

def gather(grid):
    """(B,T,H,W,C)→(B,T,563,C)"""
    return grid[:, :, pt_to_row_t, pt_to_col_t, :]

test = torch.randn(2, 168, 563, 2)
sc = scatter(test)
ga = gather(sc)
diff = (test - ga).abs().max().item()
print(f"\n=== → Validation ===")
print(f"max|Δ| = {diff:.2e} (expected=0)")
assert diff == 0.0


np.savez_compressed(os.path.join(os.path.dirname(__file__), "e2_data", "grid_mapping.npz"),
                    pt_to_row=pt_to_row, pt_to_col=pt_to_col,
                    lat=p.lat, lon=p.lon, ocean=p.ocean,
                    latn=p.latn, lonn=p.lonn,
                    H=H, W=W, n=p.n)
print('Saved grid_mapping.npz')
