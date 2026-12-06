# -*- coding: utf-8 -*-
'Slow11 frozen.'






import numpy as np

def compute_slow11_f64(feat_u, feat_v, doy):
    'Compute slow11 f64.'


    T = feat_u.shape[0]
    um = np.nanmean(feat_u.astype(np.float64), axis=1)
    vm = np.nanmean(feat_v.astype(np.float64), axis=1)
    def trail(x, w):
        c = np.cumsum(np.insert(x, 0, 0.0))
        out = np.empty(T, np.float64)
        out[w-1:] = (c[w:] - c[:-w]) / w
        out[:w-1] = c[1:w] / np.arange(1, w)
        return out
    cal_s = np.sin(2 * np.pi * doy.astype(np.float64) / 365.25)
    cal_c = np.cos(2 * np.pi * doy.astype(np.float64) / 365.25)
    S = np.stack([trail(um,24), trail(vm,24), trail(um,72), trail(vm,72),
                  trail(um,168), trail(vm,168),
                  trail(um,24)-trail(um,168), trail(vm,24)-trail(vm,168),
                  cal_s, cal_c, np.ones(T)], axis=1)
    return S.astype(np.float32)
