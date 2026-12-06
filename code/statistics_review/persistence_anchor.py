"""Reference formulas for a residual relative to the issue-time direction."""
import numpy as np


def valid_direction(sc):
    sc = np.asarray(sc)
    return np.isfinite(sc).all(axis=-1) & (sc != 0).any(axis=-1)


def _angle(sc):
    sc = np.asarray(sc, dtype=np.float64)
    return np.arctan2(sc[..., 0], sc[..., 1])


def residual_target(issue_sc, target_sc):
    """Inputs are [B,2] and [B,L,2] in (sin,cos) order."""
    assert np.all(valid_direction(issue_sc)) and np.all(valid_direction(target_sc))
    direction = _angle(target_sc) - _angle(issue_sc)[:, None]
    return np.stack((np.sin(direction), np.cos(direction)), axis=-1)


def decode(issue_sc, residual_sc):
    """Return circular degrees for [B,L,2] residual predictions."""
    assert np.all(valid_direction(issue_sc)) and np.isfinite(residual_sc).all()
    return np.degrees(_angle(issue_sc)[:, None] + _angle(residual_sc)) % 360.0


def self_test():
    def sc(deg):
        angle = np.radians(deg)
        return np.stack((np.sin(angle), np.cos(angle)), axis=-1)

    issue = np.array([359, 1, 170])
    target = np.array([[1, 358], [359, 2], [0, 350]])
    zero = np.broadcast_to([0.0, 1.0], (3, 2, 2))
    np.testing.assert_allclose(decode(sc(issue), zero), np.repeat(issue[:, None], 2, axis=1), atol=1e-10)
    restored = decode(sc(issue), residual_target(sc(issue), sc(target)))
    np.testing.assert_allclose((restored - target + 180) % 360 - 180, 0, atol=1e-10)
    assert not valid_direction([0.0, 0.0]) and not valid_direction([np.nan, 1.0])
    print('persistence residual checks passed')


if __name__ == '__main__':
    self_test()
