"""Elites are not placed; they emerge. Anyone whose wealth, office, skill, magic or following puts
them near the top of their realm becomes notable. Ordinary people attach to local patrons who can
offer protection and income, and patrons with more clients attract more (preferential attachment),
so a few 'big men' grow out of many small ones."""

import numpy as np

from .config import OCC, SK
from .economy import credit_income


def yearly(S):
    reputation(S)
    notables(S)
    patrons(S)


def reputation(S):
    pp = S.pp
    pp.rep *= 0.93
    rich = pp.alive & (pp.wealth > 40)
    pp.rep[rich] += 0.05 * np.log1p(pp.wealth[rich] / 40)
    pp.rep[pp.alive & (pp.occ == OCC["mage"])] += 0.03 * pp.power[pp.alive & (pp.occ == OCC["mage"])]


def status_score(S):
    pp = S.pp
    return (np.log1p(np.maximum(pp.wealth, 0)) + 0.6 * pp.rep + 0.06 * pp.edu + 0.4 * np.minimum(pp.power, 6)
            + 0.8 * np.isin(pp.occ, [OCC["landlord"], OCC["owner"], OCC["mage"]]))


def notables(S):
    pp = S.pp
    s = status_score(S)
    adult = pp.alive & (S.age >= 18)
    pp.notable[:] = False
    owner = S.prov_owner[pp.prov]
    for si in range(len(S.states) + 1):
        idx = np.flatnonzero(adult & (owner == (si if si < len(S.states) else -1)))
        if len(idx) < 10:
            continue
        cut = np.quantile(s[idx], 0.99)
        pp.notable[idx[s[idx] >= cut]] = True
    pp.notable[pp.alive & (pp.rank >= 2)] = True          # lords are notable by birth
    for st in S.states:
        if st.alive:
            for pid in [st.leader] + st.council + st.generals:
                i = pp.one(pid)
                if i >= 0:
                    pp.notable[i] = True
    for org in S.orgs:
        if org.alive and org.leader >= 0:
            i = pp.one(org.leader)
            if i >= 0:
                pp.notable[i] = True
    S.status = s


def patrons(S):
    pp, rng = S.pp, S.rng
    n_prov = S.world.n_prov
    adult = pp.alive & (S.age >= 18)
    pat_row = pp.idx(pp.patron)
    soldier = pp.occ == OCC["soldier"]
    lost = adult & ~soldier & ((pat_row < 0) | (rng.random(pp.n) < 0.08))
    lost &= ~pp.notable
    clients = np.bincount(np.maximum(pat_row[pat_row >= 0], 0), minlength=pp.n)
    note = np.flatnonzero(pp.notable & pp.alive)
    if len(note) == 0:
        return
    armed = np.zeros(pp.n)
    armed[note] = 0
    attract = (clients[note] + 1.0) ** 0.8 * (1 + np.log1p(np.maximum(pp.wealth[note], 0))) \
        * (1 + 0.3 * pp.rep[note] + 0.2 * np.minimum(pp.power[note], 5))
    prov_n = pp.prov[note]
    for p in np.unique(pp.prov[lost]):
        seekers = np.flatnonzero(lost & (pp.prov == p))
        here = note[prov_n == p]
        wt = attract[prov_n == p]
        if len(here) == 0:
            continue
        choice = rng.choice(len(here), len(seekers), p=wt / wt.sum())
        pp.patron[seekers] = pp.pid[here[choice]]
        pp.loy_patron[seekers] = 0.2
    # patronage: patrons share a little of their income; clients grow loyal to generous patrons
    pat_row = pp.idx(pp.patron)
    has = np.flatnonzero(pp.alive & (pat_row >= 0) & ~soldier)
    if len(has) == 0:
        return
    cnt = np.bincount(pat_row[has], minlength=pp.n)
    pool = np.where(cnt > 0, 0.03 * np.maximum(pp.last_income, 0), 0.0)
    pool = np.minimum(pool, np.maximum(pp.wealth, 0) * 0.5)
    pp.wealth -= pool
    gift = pool[pat_row[has]] / np.maximum(cnt[pat_row[has]], 1)
    pp.wealth[has] += gift
    pp.loy_patron[has] = np.clip(0.92 * pp.loy_patron[has] + 0.08 + 0.3 * np.tanh(gift), 0, 1)
