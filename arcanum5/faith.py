"""Schism.

A church that holds a fifth of the land, in a world that has learned to print, is an argument
waiting to happen. Someone makes it: a priest or a scholar with more conscience than caution.
His following spreads from town to town among people who can read, faster where the prince
looks away and fastest where the prince joins them. And princes have a reason to join: a ruler
who breaks with the old church takes its lands (Henry VIII's dissolution of the monasteries
brought the crown a quarter of England's land; most of it was sold within a generation, and
made a new gentry). After that the realms are divided by faith, and the wars of religion, the
persecutions and the risings for the faith that the rest of the model already knows how to
have, follow by themselves.

Nothing here is dated. The schism needs printing, readers and a rich church; it comes when it
comes, and in some worlds never."""

import numpy as np

from . import names
from .config import OCC
from .orgs import Church

MAX_FAITHS = 6


def yearly(S):
    if not hasattr(S, "faith_parent"):
        S.faith_parent = {}          # new faith -> the church it broke from
        S.faith_year = {}
    schism(S)
    if S.faith_parent:
        spread(S)
        princes(S)
        clergy(S)


def _printing(S):
    if S.P.get("tier1_known", True):
        return True
    i = next((k for k, it in enumerate(S.items) if it["name"] == "printing press"), -1)
    return any(st.alive and i in st.known for st in S.states)


def _share(S, r):
    """Share of each province's people who keep faith r."""
    pp, n = S.pp, S.world.n_prov
    al = pp.alive
    tot = np.bincount(pp.prov[al], minlength=n)
    mine = np.bincount(pp.prov[al & (pp.religion == r)], minlength=n)
    return mine / np.maximum(tot, 1), tot


def schism(S):
    pp, rng, w = S.pp, S.rng, S.world
    if len(S.religion_names) >= MAX_FAITHS or len(S.faith_parent) >= 2 or not _printing(S):
        return
    if S.faith_year and S.year - max(S.faith_year.values()) < 60:
        return
    # the church that has most to answer for: the one with the most land
    land = np.zeros(len(S.religion_names))
    mk = S.manor_kind == 1
    if mk.any():
        pop = getattr(S, "pop_prov", np.ones(w.n_prov))
        np.add.at(land, S.manor_church[mk], (S.manor_share * pop[S.manor_prov])[mk])
    if land.sum() <= 0:
        return
    r = int(land.argmax())
    church_share = land[r] / max(float(getattr(S, "pop_prov", np.ones(1)).sum()), 1.0)
    lit = float(np.mean((pp.edu[pp.alive & (S.age >= 16)] >= 3)))
    p = 0.02 * min(1.0, church_share / 0.12) * min(1.0, lit / 0.12)
    if rng.random() > p:
        return
    cand = np.flatnonzero(pp.alive & (pp.religion == r) & (S.age >= 28) & (S.age <= 60) & (pp.edu >= 5)
                          & np.isin(pp.occ, [OCC["clergy"], OCC["scholar"]]) & (pp.piety > 0.55))
    if len(cand) == 0:
        return
    lead = int(cand[np.argmax(pp.O[cand] - pp.A[cand] + 0.5 * pp.iq[cand] + rng.normal(0, 0.5, len(cand)))])
    k = len(S.religion_names)
    name = names.faith_name(S.P["seed"], ("faith", k, S.year))
    tries = 0
    while name in S.religion_names and tries < 5:
        tries += 1
        name = names.faith_name(S.P["seed"], ("faith", k, S.year, tries))
    S.religion_names.append(name)
    ch = S.add_org(Church, kind="church", name=name, religion=k, cash=0.0)
    ch.targets = {"clergy": 0}
    S.tithe_by_rel = np.append(S.tithe_by_rel, 0.0)
    S.faith_parent[k] = r
    S.faith_year[k] = S.year
    S.faith_hearth = getattr(S, "faith_hearth", {})
    p0 = int(pp.prov[lead])
    S.faith_hearth[k] = p0
    pid = int(pp.pid[lead])
    S.remember(pid)
    pp.notable[lead] = True
    pp.rep[lead] += 3
    here = np.flatnonzero(pp.alive & (pp.prov == p0) & (pp.religion == r) & (S.age >= 14))
    go = here[rng.random(len(here)) < np.where(pp.edu[here] >= 2, 0.5, 0.15)]
    pp.religion[go] = k
    pp.religion[lead] = k
    si = int(S.prov_owner[p0])
    what = "priest" if pp.occ[lead] == OCC["clergy"] else "scholar"
    S.log.change(si, "schism", faith=k, parent=r, prov=p0, founder=pid)
    S.log.note("schism", f"{S.name(pid)}, a {what} of {w.prov_names[p0]}, breaks with the {S.religion_names[r]} over "
               f"its wealth and its pardons. His followers call themselves the {name}.", state=si, prov=p0, pid=pid)


def spread(S):
    """The new faith travels along the roads to people who can read, and to their neighbours."""
    pp, rng, w = S.pp, S.rng, S.world
    n = w.n_prov
    for k, r in S.faith_parent.items():
        age = S.year - S.faith_year[k]
        if age > 120:
            continue
        share, tot = _share(S, k)
        reach = share.copy()
        for p in np.flatnonzero(share > 0.03):
            for q in w.prov_adj[p]:
                reach[q] = max(reach[q], 0.6 * share[p])
        own = S.prov_owner
        st_rel = np.array([S.states[o].religion if o >= 0 else -1 for o in own])
        pers = np.array([S.states[o].persecutes if o >= 0 else -1 for o in own])
        zeal = np.where(st_rel == k, 2.2, np.where(pers == k, 0.35, 1.0))
        # once the old church has lost a quarter of its flock it mends its ways and fights back
        lost = float((pp.religion[pp.alive] == k).mean()) / max(float(np.isin(pp.religion[pp.alive], [k, r]).mean()), 1e-9)
        counter = 0.45 if lost > 0.25 else 1.0
        rate = 0.035 * np.sqrt(np.clip(reach, 0, 1)) * zeal * (1.0 if age < 60 else 0.4) * counter
        # not everyone is open to it: the curious, the lettered, and those whose prince has gone over
        open_ = pp.O + 0.5 * (pp.edu >= 2) + 0.9 * (st_rel[pp.prov] == k) - 0.6 * (pp.piety > 0.75) > 0.25
        cand = np.flatnonzero(pp.alive & (pp.religion == r) & (S.age >= 14) & (rate[pp.prov] > 0)
                              & (pp.occ != OCC["clergy"]) & open_)
        if len(cand) == 0:
            continue
        pr = rate[pp.prov[cand]] * (0.5 + 1.2 * (pp.edu[cand] >= 2) + 0.5 * (pp.occ[cand] != OCC["farmer"])
                                    - 0.6 * (pp.piety[cand] > 0.75) + 0.3 * np.clip(pp.O[cand], -1, 1))
        conv = cand[rng.random(len(cand)) < np.clip(pr, 0, 0.5)]
        pp.religion[conv] = k
        # children follow their parents
        kids = np.flatnonzero(pp.alive & (S.age < 14) & (pp.religion == r))
        if len(kids):
            mo = pp.idx(pp.mother[kids])
            sw = kids[(mo >= 0) & (pp.religion[np.maximum(mo, 0)] == k)]
            pp.religion[sw] = k


def princes(S):
    """A ruler who goes over to the new faith takes the old church's lands for the crown."""
    pp, rng, w = S.pp, S.rng, S.world
    from . import nobility
    for k, r in S.faith_parent.items():
        share, tot = _share(S, k)
        for si, st in enumerate(S.states):
            if not st.alive or st.religion != r or st.gov == "Theocracy":
                continue
            own = S.prov_owner == si
            if not own.any() or tot[own].sum() == 0:
                continue
            here = float((share * tot)[own].sum() / tot[own].sum())
            cap = float(share[st.capital])
            row = pp.one(st.leader)
            if row < 0 or max(here, 0.7 * cap) < 0.12:
                continue
            church = S.manor_kind == 1
            prize = float((S.manor_share * own[S.manor_prov])[church & (S.manor_church == r)].sum())
            broke = st.debt > getattr(st, "revenue_last", 1.0) or st.cash < 0.2 * getattr(st, "revenue_last", 1.0)
            p = 0.03 + 0.12 * here + 0.03 * min(prize, 3) + 0.05 * broke - 0.06 * float(pp.piety[row] > 0.8) \
                + 0.03 * float(np.clip(pp.amb[row], -1, 2))
            if pp.religion[row] == k:
                p += 0.2
            if rng.random() > p:
                continue
            st.religion = k
            pp.religion[row] = k
            took = np.flatnonzero(church & (S.manor_church == r) & own[S.manor_prov])
            S.manor_kind[took] = 2                          # church manors become crown manors
            nobility.refresh_rent_share(S)
            st.authority = float(min(0.95, st.authority + 0.05))
            st.legitimacy -= 0.1 * (1 - here)
            old = S.religion_names[r]
            for h in S.houses:                               # lords of the old faith take it ill
                hd = pp.one(h.leader)
                if h.alive and h.realm == si and hd >= 0 and pp.religion[hd] == r:
                    h.grudge += 0.15
            S.log.change(si, "reformation", faith=k, parent=r, manors=int(len(took)))
            S.log.note("schism", f"{st.ruler_title} {S.name(st.leader)} of {st.name} goes over to the "
                       f"{S.religion_names[k]}" + (f"; the lands of the {old} in {st.name} are taken for the crown."
                                                  if len(took) else "."), state=si)


def clergy(S):
    """Priests who changed their faith serve its church (and are paid by it, if it can pay)."""
    pp = S.pp
    cl = np.flatnonzero(pp.alive & np.isin(pp.occ, [OCC["clergy"], OCC["healer"]]) & (pp.employer >= 0))
    if len(cl) == 0:
        return
    ids = np.array([c.id for c in S.churches])
    rel_of = {c.id: c.religion for c in S.churches}
    emp_rel = np.array([rel_of.get(int(e), -1) for e in pp.employer[cl]])
    wrong = cl[(emp_rel >= 0) & (emp_rel != pp.religion[cl])]
    if len(wrong):
        pp.employer[wrong] = ids[pp.religion[wrong]]
