"""Deterministic sampling of Haar states and bases."""
import numpy as np
from threadpoolctl import threadpool_limits


def indexed_rng(seed, domain, d, *indices):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [int(seed), int(domain), int(d), *map(int, indices)])))


def states(seed, d, ids):
    out = np.empty((d, len(ids)), np.complex128)
    for j, sid in enumerate(ids):
        rng = indexed_rng(seed, 1001, d, sid)
        z = rng.standard_normal(d) + 1j*rng.standard_normal(d)
        out[:, j] = z / np.linalg.norm(z)
    return out


def basis(seed, d, repeat, index):
    rng = indexed_rng(seed, 2001, d, repeat, index)
    z = rng.standard_normal((d, d)) + 1j*rng.standard_normal((d, d))
    # Canonical CPU sampling is identical for all numerical backends.
    with threadpool_limits(limits=1):
        q, r = np.linalg.qr(z)
    diag = np.diag(r)
    return q * (diag/np.abs(diag))[None, :]
