"""Atomic, signature-bound h10 blocks; readers gather explicit issue/grid keys."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np


class H10Cache:
    def __init__(self, root, total_rows, points, features, block_rows, signature, create=False, max_open=8):
        self.root = Path(root)
        self.total_rows, self.points, self.features = int(total_rows), int(points), int(features)
        self.block_rows, self.max_open = int(block_rows), int(max_open)
        self.signature = signature
        self.maps = OrderedDict()
        header = {"format": 1, "total_rows": self.total_rows, "points": self.points,
                  "features": self.features, "block_rows": self.block_rows,
                  "dtype": "float32", "signature": signature}
        p = self.root / "header.json"
        if p.exists():
            if json.loads(p.read_text(encoding="utf-8")) != header:
                raise ValueError("Cached feature source or layout does not match")
        elif create:
            self.root.mkdir(parents=True, exist_ok=True)
            self._json_atomic(p, header)
        else:
            raise FileNotFoundError(p)

    @staticmethod
    def _json_atomic(path, value):
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
        tmp.replace(path)

    def paths(self, bi):
        return self.root / f"block_{bi:06d}.npy", self.root / f"block_{bi:06d}.json"

    def ready(self, bi):
        data, cert = self.paths(bi)
        return data.is_file() and cert.is_file()

    def write_block(self, bi, values):
        start = int(bi) * self.block_rows
        if not 0 <= start < self.total_rows: raise IndexError(bi)
        expected = (min(self.block_rows, self.total_rows-start), self.points, self.features)
        values = np.asarray(values)
        if values.shape != expected or values.dtype != np.float32:
            raise ValueError(f"Feature block must be float32 {expected}; received {values.dtype} {values.shape}")
        path, cert = self.paths(bi)
        tmp = path.with_suffix(path.suffix + ".part")
        with tmp.open("wb") as f: np.save(f, values, allow_pickle=False)
        h = hashlib.sha256()
        with tmp.open("rb") as f:
            while part := f.read(8*1024*1024): h.update(part)
        tmp.replace(path)
        self._json_atomic(cert, {"signature": self.signature, "start": start, "rows": expected[0],
                                 "shape": list(expected), "sha256": h.hexdigest(), "bytes": path.stat().st_size})

    def _mapped(self, bi):
        if bi in self.maps:
            self.maps.move_to_end(bi)
            return self.maps[bi]
        path, cert = self.paths(bi)
        if not self.ready(bi): raise FileNotFoundError(f"Feature block {bi} has not been committed")
        meta = json.loads(cert.read_text(encoding="utf-8"))
        if meta["signature"] != self.signature: raise ValueError("Block source mismatch")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(a.shape) != meta["shape"] or a.dtype != np.float32:
            raise ValueError("Feature block shape/dtype mismatch")
        self.maps[bi] = a
        while len(self.maps) > self.max_open:
            _, old = self.maps.popitem(last=False)
            old._mmap.close()
        return a

    def gather(self, times, points):
        t, p = np.asarray(times, dtype=np.int64), np.asarray(points, dtype=np.int64)
        if t.ndim != 1 or p.shape != t.shape: raise ValueError("Expected parallel 1-D sample keys")
        if np.any((t < 0) | (t >= self.total_rows) | (p < 0) | (p >= self.points)):
            raise IndexError("Issue/grid key is outside the cached data axis")
        out = np.full((len(t), self.features), np.nan, np.float32)
        filled = np.zeros(len(t), bool)
        for bi in np.unique(t // self.block_rows):
            positions = np.flatnonzero(t // self.block_rows == bi)
            a = self._mapped(int(bi))
            # One direct indexed assignment: chained fancy indexing would silently write a copy.
            out[positions] = a[t[positions] - int(bi)*self.block_rows, p[positions]]
            filled[positions] = True
        assert filled.all(), "Cache gather failed to populate every requested key"
        return out

    def close(self):
        while self.maps:
            _, a = self.maps.popitem()
            a._mmap.close()
