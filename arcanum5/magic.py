"""Magic: inherited, rare, personal. Young mages travel to the academies at ley sites as
apprentices; study makes them stronger; the strongest master at each academy holds its chair and
grows stronger with every apprentice under them (the worst kind of tenured professor).

Magic destabilizes technology: mechanized works near mages wear out faster than their workers can
mend them. Mages low in honesty-humility prey on the people around them; benevolent ones heal.
States decide whether to employ, zone or expel them, and mages decide whether to put up with it."""

import numpy as np

from .config import OCC, TR
from .economy import credit_income
from .world import box_sum


def innate(S, idx):
    P = S.P
    return np.exp(P["power_steepness"] * (S.pp.attune[idx] - P["mage_z"]))


def tick(S):
    pp, P, w = S.pp, S.P, S.world
    alive = pp.alive
    a = S.age
    mage = np.flatnonzero(alive & np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]]) & (a >= 15))
    minor = np.flatnonzero(alive & np.isin(pp.occ, [OCC["healer"], OCC["battlemage"]]))
    pp.power[:] = 0
    lev = S.academy_power_lever()
    if len(mage):
        s2d = P["study_to_double"]
        pp.power[mage] = innate(S, mage) * (1 + np.minimum(pp.study[mage], s2d) / s2d) * lev[mage]
        pp.power[mage] += chair_bonus(S, mage)
    if len(minor):
        pp.power[minor] = innate(S, minor)
    cell = pp.x.astype(np.int64) * w.H + pp.y
    ncell = w.W * w.H
    weight = np.where(np.isin(pp.occ, [OCC["healer"], OCC["battlemage"]]), 0.3, 1.0)
    src = np.bincount(cell[alive], (pp.power * weight)[alive], minlength=ncell).reshape(w.W, w.H)
    S.magic_field = box_sum(src, 2) * (1 + w.ley)
    field = S.magic_field.ravel()
    for f in S.firms:
        if not f.alive or f.mechanization <= 0.05:
            continue
        m = field[f.cell]
        if m <= 0:
            continue
        res = S.lever_arr("magic_resistance")[S.prov_owner[f.prov]]
        loss = P["destabilize"] / S.TPY * m * f.mechanization / res
        f.condition = max(0.0, f.condition - loss)
        st = S.prov_owner[f.prov]
        if st >= 0:
            S.states[st].magic_damage_year = getattr(S.states[st], "magic_damage_year", 0.0) + loss
    predation(S, mage, cell)


def chair_bonus(S, mage):
    """Each academy's strongest master gains power from every apprentice there."""
    pp, P, w = S.pp, S.P, S.world
    bonus = np.zeros(len(mage))
    x, y = pp.x[mage], pp.y[mage]
    for ac in S.academies:
        if not ac.alive:
            continue
        ax, ay = divmod(ac.cell, w.H)
        near = (np.abs(x - ax) <= 2) & (np.abs(y - ay) <= 2)
        if not near.any():
            continue
        appr = near & (pp.occ[mage] == OCC["apprentice"])
        masters = np.flatnonzero(near & (pp.occ[mage] == OCC["mage"]))
        if len(masters) == 0:
            continue
        best = masters[np.argmax(innate(S, mage[masters]) * (1 + pp.study[mage[masters]] / 40))]
        bonus[best] = P["apprentice_bonus"] * appr.sum()
        pid = int(pp.pid[mage[best]])
        if ac.leader != pid:
            if innate(S, mage[best:best + 1])[0] > 0.5:
                S.remember(pid)
                S.log.note("chair", f"{S.name(pid)} takes the chair of the {ac.name} ({int(appr.sum())} apprentices).",
                           org=ac.id, pid=pid)
            ac.leader = pid
    return bonus


def predation(S, mage, cell):
    """Masters with little honesty-humility take what they want from the people around them."""
    pp, P, w = S.pp, S.P, S.world
    if len(mage) == 0:
        return
    pred = mage[(pp.occ[mage] == OCC["mage"]) & (pp.H[mage] < -1.2) & (pp.power[mage] > 1.0)]
    good = mage[(pp.occ[mage] == OCC["mage"]) & (pp.H[mage] > 0.8) & (pp.A[mage] > 0)]
    ncell = w.W * w.H
    if len(good):
        heal = np.bincount(cell[good], pp.power[good], minlength=ncell).reshape(w.W, w.H)
        S.mage_heal = box_sum(heal, 1)
    else:
        S.mage_heal = np.zeros((w.W, w.H))
    if len(pred) == 0:
        return
    src = np.bincount(cell[pred], pp.power[pred], minlength=ncell).reshape(w.W, w.H)
    pf = box_sum(src, 1).ravel()
    adult = np.flatnonzero(pp.alive & (S.age >= 16) & ~np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]]))
    near = adult[pf[cell[adult]] > 0]
    if len(near) == 0:
        return
    rate = P["predation_rate"] * np.minimum(1, pf[cell[near]] / 3)
    take = np.maximum(pp.wealth[near], 0) * rate
    pp.wealth[near] -= take
    harmed = near[S.rng.random(len(near)) < 0.04 * np.minimum(pf[cell[near]], 3)]
    pp.trauma[harmed, TR["magic"]] = np.minimum(pp.trauma[harmed, TR["magic"]] + 1, 250)
    pp.griev[harmed] += 0.3
    pp.anger[harmed] += 0.4
    S.mage_harm += 0.03 * src
    takings = np.bincount(cell[near], take, minlength=ncell).reshape(w.W, w.H)
    pool = box_sum(takings, 1).ravel()
    share = pool[cell[pred]] * pp.power[pred] / np.maximum(pf[cell[pred]], 1e-9)
    credit_income(S, pred, share, tax=False, tithe=False)
    S.mage_takings += float(take.sum())


def yearly(S):
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    alive = pp.alive
    sites = np.array(w.ley_sites)
    mage = np.flatnonzero(alive & np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]]))
    if len(mage):
        d = np.abs(sites[None, :, 0] - pp.x[mage, None]) + np.abs(sites[None, :, 1] - pp.y[mage, None])
        at = d.min(1) <= 3
        appr = pp.occ[mage] == OCC["apprentice"]
        pp.study[mage] += np.where(appr, np.where(at, 1.0, 0.3), np.where(at, 0.5, 0.1))
        # apprentices seek out an academy
        go = mage[appr & ~at & (rng.random(len(mage)) < 0.5)]
        if len(go):
            nearest = np.argmin(np.abs(sites[None, :, 0] - pp.x[go, None]) + np.abs(sites[None, :, 1] - pp.y[go, None]), 1)
            pp.x[go], pp.y[go] = sites[nearest, 0], sites[nearest, 1]
            pp.prov[go] = w.prov_map[sites[nearest, 0], sites[nearest, 1]]
        # apprentices are kept by their academy
        appr_i = mage[appr]
        credit_income(S, appr_i, np.full(len(appr_i), 1.0), tax=False, tithe=False)
    service(S)
    policies(S)
    research(S)
    remember_great(S)


def service(S):
    """Where rulers employ mages, some masters take royal service: wages for loyalty."""
    pp, rng = S.pp, S.rng
    masters = np.flatnonzero(pp.alive & (pp.occ == OCC["mage"]))
    if len(masters) == 0:
        return
    st = S.prov_owner[pp.prov[masters]]
    pol = S.magepol_arr[st]
    gov = np.array([s.gov for s in S.states] + ["none"])[st]
    employs = (pol == 0) & np.isin(gov, ["Monarchy", "Junta", "Warlord", "Mage-ruled", "Theocracy"])
    join = masters[employs & ~pp.court[masters] & (pp.H[masters] > -0.4) & (rng.random(len(masters)) < 0.12)]
    pp.court[join] = True
    pp.employer[join] = S.state_org_id[S.prov_owner[pp.prov[join]]]
    leave = masters[pp.court[masters] & ~employs]
    pp.court[leave] = False
    pp.employer[leave] = -1


def policies(S):
    """Zoning moves mages away from industry; expulsion drives them to friendlier realms."""
    pp, rng, w = S.pp, S.rng, S.world
    mages = np.flatnonzero(pp.alive & np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]]) & ~pp.court)
    if len(mages) == 0:
        return
    st = S.prov_owner[pp.prov[mages]]
    pol = S.magepol_arr[st]
    friendly = [i for i, s in enumerate(S.states) if s.alive and s.mage_policy == 0]
    smog = S.smog.ravel()
    cell = pp.x.astype(np.int64) * w.H + pp.y
    zone = mages[(pol == 1) & (smog[cell[mages]] > 0.5)]
    for i in zone:
        cells = w.prov_cells[pp.prov[i]]
        quiet = cells[smog[cells] < 0.3]
        if len(quiet):
            c = int(rng.choice(quiet))
            pp.x[i], pp.y[i] = divmod(c, w.H)
    if len(zone):
        pp.griev[zone] += 0.5
        S.log.count("mages zoned", len(zone))
    exp = mages[(pol >= 2) & (rng.random(len(mages)) < 0.3)]
    if len(exp):
        pp.griev[exp] += 1.0
        pp.trust[exp] -= 0.5
        if friendly:
            dest = rng.choice(friendly, len(exp))
            caps = np.array([S.states[d].capital for d in dest])
            pp.prov[exp] = caps
            pp.x[exp], pp.y[exp] = np.divmod(w.prov_capital[caps], w.H)
        else:
            S.exiled += len(exp)
            from .demography import kill
            kill(S, exp, cause="exile")
        S.log.count("mages expelled", len(exp))
        for si in np.unique(st[np.isin(mages, exp)]):
            if si >= 0:
                k = int((S.prov_owner[pp.prov[exp]] != si).sum())
                S.log.note("expulsion", f"{S.states[si].name} drives out {len(exp)} mages.", state=int(si))
                break


SPELL_LEVERS = ["power", "healing", "battle"]


def research(S):
    """Academies accumulate arcane knowledge; now and then a chair publishes something new."""
    rng = S.rng
    pp = S.pp
    for ac in S.academies:
        if not ac.alive:
            continue
        r = pp.one(ac.leader)
        if r < 0:
            continue
        ac.knowledge += 0.2 + 0.3 * max(0.0, float(pp.iq[r])) + 0.1 * float(pp.O[r])
        if ac.knowledge > 3 + 2 * len(ac.spells) and rng.random() < 0.3:
            kind = SPELL_LEVERS[rng.integers(len(SPELL_LEVERS))]
            ac.spells.add((kind, len(ac.spells)))
            ac.power_lever = getattr(ac, "power_lever", 1.0) * (1.04 if kind == "power" else 1.0)
            S.log.note("spell", f"The {ac.name} under {S.name(ac.leader)} masters a new art of {kind}.", org=ac.id)


def remember_great(S):
    pp = S.pp
    dead = np.flatnonzero(S.dead_this_year & (pp.occ == OCC["mage"]) & (pp.power >= 3))
    for i in dead:
        pid = int(pp.pid[i])
        S.remember(pid)
        kind = "benevolent" if pp.H[i] > 0.8 else "predatory" if pp.H[i] < -0.8 else "aloof"
        S.log.note("great death", f"The great mage {S.name(pid)} ({kind}) dies at {int(S.age[i])}.", pid=pid)
