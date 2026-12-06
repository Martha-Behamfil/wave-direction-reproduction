# -*- coding: utf-8 -*-
'Chunked build.'


import sys, os, gc
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

def chunked_build_h10(p, doy, hour, _u, _v, _true, t, pt, CTX=168, max_span=500):
    'Chunked build h10.'




    B = len(t)
    order = np.argsort(t)  
    t_sorted, pt_sorted = t[order], pt[order]

    results = np.zeros((B, 347), dtype=np.float32)
    i = 0
    while i < B:
        
        j = i + 1
        while j < B and t_sorted[j] - t_sorted[i] < max_span:
            j += 1

        
        t_blk = t_sorted[i:j]
        pt_blk = pt_sorted[i:j]

        
        lo = max(0, int(t_blk.min()) - CTX)
        hi = int(t_blk.max()) + 1
        win = {"doy": doy[lo:hi], "hour": hour[lo:hi],
               "u": _u[lo:hi], "v": _v[lo:hi],
               "true": {k: vv[lo:hi] for k, vv in _true.items()}}

        try:
            F_blk = p.build_feats(win, 0, "h10")  # (hi-lo, 563, 347)
            
            idx = t_blk - lo  
            results[order[i:j]] = F_blk[idx, pt_blk, :]
            del F_blk
        except MemoryError:
            
            
            
            sub_span = max_span // 2
            for k in range(i, j):
                tk, pk = t_sorted[k:k+1], pt_sorted[k:k+1]
                lo2 = max(0, int(tk[0]) - CTX)
                hi2 = int(tk[0]) + 1
                win2 = {"doy": doy[lo2:hi2], "hour": hour[lo2:hi2],
                        "u": _u[lo2:hi2], "v": _v[lo2:hi2],
                        "true": {kk: vv[lo2:hi2] for kk, vv in _true.items()}}
                F2 = p.build_feats(win2, 0, "h10")
                local_row = int(tk[0]) - lo2
                assert 0 <= local_row < F2.shape[0]
                results[order[k]] = F2[local_row, int(pk[0]), :]
                del F2

        gc.collect()  
        i = j

    return results  


def chunked_build_h10_and_slow11(p, doy, hour, _u, _v, _true, SLOW11, t, pt, CTX=168, max_span=500):
    'Chunked build h10 and slow11.'


    F10 = chunked_build_h10(p, doy, hour, _u, _v, _true, t, pt, CTX, max_span)
    F11 = SLOW11[t]  
    return np.concatenate([F10, F11], axis=1)  # (B, 358)
