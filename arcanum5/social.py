"""The social network: who influences whom. Rebuilt once a year as a sparse matrix.

Ties: spouse, parents and children, a few neighbors in the same place, a few coworkers.
Spreading something through the network (trust, a rumor, the courage to riot) is one sparse
matrix multiplication: `S.W @ values` gives each person the average of their contacts."""

import numpy as np
from scipy.sparse import csr_matrix, diags


def _random_partners(groups, k, rng):
    """For each person, k random others sharing their group id (groups < 0 are skipped)."""
    n = len(groups)
    valid = np.flatnonzero(groups >= 0)
    if len(valid) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    order = valid[np.argsort(groups[valid], kind="stable")]
    g = groups[order]
    start = np.searchsorted(g, g, "left")
    end = np.searchsorted(g, g, "right")
    cnt = end - start
    rows, cols = [], []
    for _ in range(k):
        pick = start + (rng.random(len(order)) * cnt).astype(np.int64)
        partner = order[pick]
        ok = partner != order
        rows.append(order[ok])
        cols.append(partner[ok])
    return np.concatenate(rows), np.concatenate(cols)


def rebuild(S):
    pp, rng, w = S.pp, S.rng, S.world
    n = pp.n
    ar = np.arange(n)
    rows, cols = [], []
    for kin in (S.kin_spouse, S.kin_mother, S.kin_father):
        ok = kin >= 0
        rows += [ar[ok], kin[ok]]
        cols += [kin[ok], ar[ok]]
    cell = pp.x.astype(np.int64) * w.H + pp.y
    r, c = _random_partners(np.where(pp.alive, cell, -1), 5, rng)
    rows.append(r)
    cols.append(c)
    r, c = _random_partners(np.where(pp.alive, pp.employer.astype(np.int64), -1), 3, rng)
    rows.append(r)
    cols.append(c)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    Wm = csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n))
    Wm.sum_duplicates()
    deg = np.asarray(Wm.sum(1)).ravel()
    S.W = diags(1.0 / np.maximum(deg, 1)).dot(Wm).tocsr()
    S.degree = deg


def extend(S, k):
    n = S.pp.n
    S.W.resize((n, n))
    S.degree = np.concatenate([S.degree, np.zeros(k)])


def spread(S, values):
    """Average of each person's contacts."""
    return S.W.dot(np.asarray(values, np.float32))
