"""Births, deaths, marriage, inheritance, schooling and growing up. Runs once a year."""

import numpy as np

from .config import OCC, SK, TR

OCC_STATUS = np.zeros(len(OCC))
for _name, _v in dict(farmer=0.0, laborer=-0.2, craftsman=0.4, merchant=1.0, clergy=0.8, soldier=0.2,
                      official=1.2, scholar=1.2, technologist=1.3, owner=1.8, landlord=2.2, bandit=-0.6,
                      apprentice=1.0, mage=2.5, healer=0.8, battlemage=1.0, idle=-0.4, servant=-0.1).items():
    OCC_STATUS[OCC[_name]] = _v

OCC_SKILL = {OCC["farmer"]: SK["farm"], OCC["craftsman"]: SK["craft"], OCC["laborer"]: SK["craft"],
             OCC["soldier"]: SK["martial"], OCC["bandit"]: SK["martial"], OCC["official"]: SK["admin"],
             OCC["merchant"]: SK["commerce"], OCC["owner"]: SK["commerce"], OCC["scholar"]: SK["scholar"],
             OCC["technologist"]: SK["scholar"], OCC["clergy"]: SK["faith"], OCC["apprentice"]: SK["arcane"],
             OCC["mage"]: SK["arcane"], OCC["healer"]: SK["arcane"], OCC["battlemage"]: SK["martial"],
             OCC["landlord"]: SK["admin"]}


def status(S):
    pp = S.pp
    return np.log1p(np.maximum(pp.wealth, 0)) + 0.08 * pp.edu + OCC_STATUS[pp.occ]


def yearly(S):
    from . import nobility
    deaths(S)
    emigrate(S)
    inherit(S)
    nobility.marry(S)
    marry(S)
    births(S)
    grow_up(S)


def emigrate(S):
    """Hungry, jobless or persecuted families near the sea take ship for lands beyond the map, as
    some fifty million Europeans did between 1815 and 1914. Cheaper shipping (the water-transport
    lever: clippers, steamers) makes the passage easier; the whole household goes."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    if not hasattr(w, "prov_coastal"):
        from scipy import ndimage
        from .world import SEA
        sea = w.terrain == SEA
        near = ndimage.binary_dilation(sea, iterations=2) & ~sea
        pm = w.prov_map
        w.prov_coastal = np.zeros(w.n_prov, bool)
        w.prov_coastal[np.unique(pm[near & (pm >= 0)])] = True
    from .economy import household
    hh = household(S)
    a = S.age
    adult = pp.alive & (a >= 16)
    n = pp.n
    idle = np.bincount(hh[adult], (pp.occ[adult] == OCC["idle"]), minlength=n)
    hungry = np.bincount(hh[pp.alive], (pp.nutr_yr[pp.alive] < 0.9), minlength=n)
    size = np.bincount(hh[pp.alive], minlength=n)
    persecuted = np.zeros(n, bool)
    st = S.prov_owner[pp.prov]
    pers = S.arr_of_state("persecutes", -1)[st]
    persecuted = pp.alive & (pers >= 0) & (pp.religion == pers)
    pers_h = np.bincount(hh[pp.alive], persecuted[pp.alive], minlength=n) > 0
    heads = np.flatnonzero(pp.alive & (hh == np.arange(n)) & (a >= 20) & (a <= 45) & ~pp.noble)
    if len(heads) == 0:
        return
    hard = (idle[heads] > 0) | (hungry[heads] > 0.5 * size[heads]) | pers_h[heads]
    lev = S.lever_arr("transport_water")[S.prov_owner[pp.prov[heads]]]
    port = w.prov_coastal[pp.prov[heads]]
    p = P["emigration"] * np.where(hard, 1.0, 0.08) * np.sqrt(lev) * np.where(port, 1.0, 0.3)
    go = heads[rng.random(len(heads)) < p]
    if len(go) == 0:
        S.emigrants_year = 0
        return
    leave = np.isin(hh, go) & pp.alive
    idx = np.flatnonzero(leave)
    pp.alive[idx] = False
    S.emigrants_year = len(idx)
    S.emigrants_total = getattr(S, "emigrants_total", 0) + len(idx)


def siler_hazard(P, age, lev_h):
    """Siler's three-part mortality: infancy, a constant adult hazard, and ageing. Public health
    and medicine (the health lever) cut all three, infancy most."""
    return (P["mortality_infant"] * np.exp(-1.0 * age) / lev_h
            + P["mortality_adult"] / lev_h ** 0.8
            + P["mortality_old"] * np.exp(0.085 * age) / lev_h ** 0.8)


def deaths(S):
    pp, P, rng = S.pp, S.P, S.rng
    n = pp.n
    w = S.world
    # deaths are drawn at year's end for the year just lived: use the age during that year, so
    # that last year's newborns face the hazards of infancy
    a = np.maximum(S.age - 0.9, 0)
    lev_h = S.lever_arr("health")[S.prov_owner[pp.prov]]
    h = siler_hazard(P, a, lev_h)
    short = np.clip(1 - pp.nutr_yr, 0, 1)
    cell = pp.x.astype(np.int64) * w.H + pp.y
    healers = S.healer_field.ravel()[cell]
    # crowded, smoky industrial districts kill (the 'urban penalty' of the 1840s) until sanitation
    # and public health (the health lever) tame them
    urban = 0.3 * (1 - np.exp(-S.smog.ravel()[cell] / 40)) / lev_h
    mult = (np.exp(P["hunger_mortality"] * short) * (2 - pp.health) * S.epidemic[pp.prov]
            * (1 + urban) * (1 - P["healer_care"] * np.clip(healers, 0, 1)))
    q = 1 - np.exp(-h * mult)
    die = pp.alive & (rng.random(n) < q)
    S.infant_deaths = int((die & (a < 1)).sum())
    # deaths hunger caused: of the underfed who died, the share who would have lived if fed
    # (the old, the newborn and the sick die in good years too)
    hunger = die & (short > 0.15)
    S.famine_deaths += np.bincount(pp.prov[hunger], 1 - np.exp(-P["hunger_mortality"] * short[hunger]),
                                   minlength=w.n_prov)
    S.deaths_natural += int(die.sum())
    kill(S, np.flatnonzero(die), cause="natural")


def kill(S, idx, cause="natural"):
    """Mark people dead and grieve them: spouses, parents and children are bereaved."""
    pp = S.pp
    idx = np.asarray(idx, np.int64)
    idx = idx[pp.alive[idx]]
    if len(idx) == 0:
        return idx
    pp.alive[idx] = False
    S.dead_this_year[idx] = True
    if cause != "natural" and (pp.noble[idx] | pp.notable[idx]).any():
        from . import nobility
        nobility.note_death(S, idx, cause)
    kin = [S.kin_spouse[idx], S.kin_mother[idx], S.kin_father[idx]]
    dead_mask = np.zeros(pp.n, bool)
    dead_mask[idx] = True
    mo, fa = S.kin_mother, S.kin_father
    children = np.flatnonzero(((mo >= 0) & dead_mask[np.maximum(mo, 0)]) |
                              ((fa >= 0) & dead_mask[np.maximum(fa, 0)]))
    k = np.concatenate([x[x >= 0] for x in kin] + [children])
    k = k[pp.alive[k]]
    t = pp.trauma[:, TR["bereaved"]]
    np.add.at(t, k, 1)
    pp.trauma[:, TR["bereaved"]] = np.minimum(t, 250)
    if cause != "natural":
        pp.anger[k] += 0.8
        pp.trauma[k, TR["violence"]] = np.minimum(pp.trauma[k, TR["violence"]] + 1, 250)
    return idx


def inherit(S):
    """The estates of the dead pass to their children (eldest takes all for landed nobility),
    then to a spouse, then to the state."""
    pp, rng = S.pp, S.rng
    n = pp.n
    dead = S.dead_this_year & (pp.wealth > 0)
    if not dead.any():
        return
    alive_i = np.flatnonzero(pp.alive)
    heirs, parents = [], []
    for kin in (S.kin_mother, S.kin_father):
        k = kin[alive_i]
        ok = (k >= 0) & dead[np.maximum(k, 0)]
        heirs.append(alive_i[ok])
        parents.append(k[ok])
    heir = np.concatenate(heirs)
    par = np.concatenate(parents)
    if len(heir):
        prim = pp.rank[par] >= 2
        # the eldest child of a lord takes the whole fortune (the land passes by its own law)
        order = np.lexsort((-S.age[heir], par))
        heir, par, prim = heir[order], par[order], prim[order]
        first = np.ones(len(par), bool)
        first[1:] = par[1:] != par[:-1]
        cnt = np.bincount(par, minlength=n)
        share = np.where(prim, np.where(first, pp.wealth[par], 0.0), pp.wealth[par] / cnt[par])
        np.add.at(pp.wealth, heir, share)
        dead[par] = False
    rest = np.flatnonzero(dead)
    sp = S.kin_spouse[rest]
    ok = (sp >= 0) & pp.alive[np.maximum(sp, 0)]
    np.add.at(pp.wealth, sp[ok], pp.wealth[rest[ok]])
    for i in rest[~ok]:
        st = S.prov_owner[pp.prov[i]]
        if st >= 0:
            S.states[st].cash += float(pp.wealth[i])
    pp.wealth[S.dead_this_year] = 0


def marry(S):
    pp, P, rng = S.pp, S.P, S.rng
    a = S.age
    alive = pp.alive
    sp = S.kin_spouse
    widowed = alive & (pp.spouse >= 0) & ~((sp >= 0) & alive[np.maximum(sp, 0)])
    pp.spouse[widowed] = -1
    # the young of noble houses wait for a match of their own rank (nobility.marry); those still
    # unmarried at thirty take a rich commoner
    single = alive & (pp.spouse < 0) & ~(pp.noble & (a < 30))
    mage = pp.attune >= P["mage_z"]
    F = np.flatnonzero(single & pp.female & (a >= 16) & (a <= 40))
    M = np.flatnonzero(single & ~pp.female & (a >= 18) & (a <= 55))
    stat = status(S)

    # mages seek mages across their realm (bloodlines, then houses)
    mf, mm = F[mage[F]], M[mage[M]]
    if len(mf) and len(mm):
        rf = S.prov_owner[pp.prov[mf]]
        rm = S.prov_owner[pp.prov[mm]]
        used = set()
        for i in mf[rng.random(len(mf)) < 0.6]:
            cand = mm[(rm == S.prov_owner[pp.prov[i]])]
            cand = [c for c in cand if c not in used]
            if cand:
                j = cand[rng.integers(len(cand))]
                used.add(j)
                _wed(S, np.array([i]), np.array([j]))
        F = F[pp.spouse[F] < 0]
        M = M[pp.spouse[M] < 0]

    n_prov = S.world.n_prov

    def pick(group):
        r = rng.random(len(group))
        g = group[np.lexsort((r, pp.prov[group]))]
        start = np.searchsorted(pp.prov[g], np.arange(n_prov + 1))
        return g, start

    F, sF = pick(F)
    M, sM = pick(M)
    nf, nm = np.diff(sF), np.diff(sM)
    k = rng.binomial(np.minimum(nf, nm), P["marriage_rate"])
    rf = np.arange(len(F)) - sF[pp.prov[F]]
    rm = np.arange(len(M)) - sM[pp.prov[M]]
    cf, cm = F[rf < k[pp.prov[F]]], M[rm < k[pp.prov[M]]]
    key_f = pp.religion[cf] * 100.0 + stat[cf]
    key_m = pp.religion[cm] * 100.0 + stat[cm]
    cf = cf[np.lexsort((key_f, pp.prov[cf]))]
    cm = cm[np.lexsort((key_m, pp.prov[cm]))]
    _wed(S, cf, cm)


def _wed(S, wives, husbands):
    pp = S.pp
    if len(wives) == 0:
        return
    pp.spouse[wives] = pp.pid[husbands]
    pp.spouse[husbands] = pp.pid[wives]
    pp.x[wives], pp.y[wives], pp.prov[wives] = pp.x[husbands], pp.y[husbands], pp.prov[husbands]
    S.kin_spouse[wives] = husbands
    S.kin_spouse[husbands] = wives


def births(S):
    pp, P, rng = S.pp, S.P, S.rng
    a = S.age
    sp = S.kin_spouse
    alive = pp.alive
    ok = alive & pp.female & (a >= 16) & (a <= 45) & (sp >= 0) & alive[np.maximum(sp, 0)]
    mothers = np.flatnonzero(ok)
    if len(mothers) == 0:
        return
    am = a[mothers]
    # the demographic transition as couples lived it: they stop once they have the family they
    # want (John Knodel found the decline began as stopping after the desired number of children,
    # not as spacing). Desired size falls with schooling and town life, and as children stop dying
    # parents stop "hoarding" births against the losses they expect; child deaths still raise the
    # births needed to reach it, so falling mortality brings births down with a lag.
    fam = P["desired_family"]
    kids = (S.kin_mother >= 0) & alive
    surviving = np.bincount(S.kin_mother[kids], minlength=pp.n)[mothers]
    lev_h = S.lever_arr("health")[S.prov_owner[pp.prov[mothers]]]
    want = fam["floor"] + fam["extra"] * np.exp(-fam["edu_decay"] * pp.edu[mothers]) \
        * np.where(pp.occ[mothers] == OCC["farmer"], 1.0, fam["town"]) * lev_h ** -fam["health"]
    stop = surviving >= want + rng.normal(0, 0.5, len(mothers))
    p = (P["fertility"] * np.exp(-((am - 25) / 8.5) ** 2) * 1.15
         * np.clip(pp.nutr_yr[mothers], 0.3, 1.0) ** 2
         * np.where(stop, 0.12, 1.0))
    mo = mothers[rng.random(len(mothers)) < p]
    fa = sp[mo]
    k = len(mo)
    if k == 0:
        return
    hz = P["heritability"]

    def inh(arr, h):
        return h * 0.5 * (arr[mo] + arr[fa]) + rng.normal(0, np.sqrt(1 - h * h / 2), k)

    pers = {t: inh(getattr(pp, t), hz["personality"]) for t in "HEXACO"}
    rel = np.where(rng.random(k) < 0.5, pp.religion[mo], pp.religion[fa])
    cols = dict(
        female=rng.random(k) < 0.5, birth=S.tick - 1 - rng.integers(0, S.TPY, k),
        x=pp.x[mo], y=pp.y[mo], prov=pp.prov[mo],
        mother=pp.pid[mo], father=pp.pid[fa], house=pp.house[fa],
        attune=inh(pp.attune, hz["attune"]), ingen=inh(pp.ingen, hz["ingen"]),
        amb=0.45 * pers["X"] - 0.4 * pers["H"] + 0.3 * pers["C"] + rng.normal(0, 0.5, k),
        religion=rel, piety=np.clip(0.5 * (pp.piety[mo] + pp.piety[fa]) + rng.normal(0, 0.12, k), 0, 1),
        trust=0.5 * (pp.trust[mo] + pp.trust[fa]), occ=OCC["child"], health=1.0, nutr=1.0,
        nutr_yr=1.0, child_nutr=np.clip(pp.nutr_yr[mo], 0.3, 1.1), expect=0.8, living=0.8,
        loy_state=0.5 * (pp.loy_state[mo] + pp.loy_state[fa]),
        **pers)
    pp.add(k, **cols)
    S.births_year += k
    S.on_people_added(k, mother_idx=mo, father_idx=fa)


def grow_up(S):
    pp, P, rng = S.pp, S.P, S.rng
    a = S.age
    alive = pp.alive
    n = pp.n
    # schooling
    kids = np.flatnonzero(alive & (a >= 6) & (a < 16))
    if len(kids):
        st = S.prov_owner[pp.prov[kids]]
        school = S.school_arr[st]
        mo = S.kin_mother[kids]
        fam = np.where(mo >= 0, pp.wealth[np.maximum(mo, 0)], 0.0)
        fa = S.kin_father[kids]
        fam = fam + np.where(fa >= 0, pp.wealth[np.maximum(fa, 0)], 0.0)
        par_edu = np.where(mo >= 0, pp.edu[np.maximum(mo, 0)], 0.0)
        urban = pp.occ[np.maximum(mo, 0)] != OCC["farmer"]
        lev = S.lever_arr("education")[st]
        rich = fam > 6 * S.cpi
        # state schools, family means and parents' own schooling; poor farm children work instead
        # and the pull of industry: where machines need people who can read, families keep children
        # at their books longer
        ind = np.clip((S.lever_arr("industry")[st] - 1.0) / 5.0, 0, 1)
        # before cheap books a schooling was a tutor or a cathedral school: money could buy little of it
        s0 = P.get("schooling_scale", 1.0)
        if s0 < 1:
            # Before cheap books a schooling was a tutor, a counting-house or a cathedral school.
            # The rich could always buy one; lettered parents passed their letters on (a clerk's
            # son becomes a clerk); the church taught the pious and quick boys it wanted for
            # itself. What printing changed was everyone else's chances.
            books = np.clip(s0 + (1 - s0) * (lev - 1.0) / 1.0, s0, 1.0)
            # "rich" is a place in the world, not a sum of money: the best-off sixth of families
            cut = np.quantile(fam, 0.84) if len(fam) > 20 else 6 * S.cpi
            rich = rich & (fam >= cut)
            chosen = (pp.piety[kids] > 0.7) & (pp.ingen[kids] > 0.3)
            p = (0.7 * school * np.sqrt(lev) + 0.12 * rich * np.maximum(books, 0.68)
                 + 0.05 * urban * books + 0.035 * np.minimum(par_edu, 8) * np.maximum(books, 0.6 * (rich | urban))
                 + 0.25 * chosen + 0.15 * ind * (urban | rich)) * np.where(rich | urban | chosen, 1.0, 0.75)
        else:
            p = (0.7 * school * np.sqrt(lev) + 0.12 * rich + 0.05 * urban + 0.025 * np.minimum(par_edu, 8)
                 + 0.15 * ind * (urban | rich)) * np.where(rich | urban, 1.0, 0.75)
        p = np.clip(p, 0, 0.9)
        pp.edu[kids] += rng.random(len(kids)) < p
        pp.child_nutr[kids] = 0.8 * pp.child_nutr[kids] + 0.2 * np.minimum(pp.nutr_yr[kids], 1.1)

    # turning sixteen: realized intelligence and starting skills
    new = np.flatnonzero(alive & (a >= 16) & (a < 17) & (pp.occ == OCC["child"]))
    if len(new):
        pp.iq[new] = (pp.ingen[new] + 0.6 * (pp.child_nutr[new] - 1) + 0.06 * (pp.edu[new] - 3)
                      + rng.normal(0, 0.2, len(new)))
        mo = S.kin_mother[new]
        fa = S.kin_father[new]
        pocc = np.where(fa >= 0, pp.occ[np.maximum(fa, 0)], np.where(mo >= 0, pp.occ[np.maximum(mo, 0)], 1))
        sk = pp.skill
        sk[new, SK["farm"]] = 0.5 + 0.5 * (pocc == OCC["farmer"]) + rng.normal(0, 0.15, len(new))
        sk[new, SK["craft"]] = 0.2 + 0.6 * (pocc == OCC["craftsman"]) + rng.normal(0, 0.15, len(new))
        sk[new, SK["martial"]] = 0.3 + 0.15 * pp.X[new] - 0.15 * pp.A[new] + 0.3 * (pocc == OCC["soldier"]) \
            + 0.25 * ~pp.female[new]
        sk[new, SK["admin"]] = 0.1 + 0.05 * pp.edu[new] + 0.15 * pp.C[new]
        sk[new, SK["commerce"]] = (0.2 + 0.6 * np.isin(pocc, [OCC["merchant"], OCC["owner"]]) + 0.1 * pp.X[new]
                                   + 0.08 * pp.iq[new] + rng.normal(0, 0.12, len(new)))
        sk[new, SK["scholar"]] = 0.05 * pp.edu[new] + 0.25 * pp.iq[new]
        sk[new, SK["faith"]] = pp.piety[new]
        sk[new, SK["arcane"]] = np.maximum(0, pp.attune[new] - 1.5)
        np.clip(sk, 0, 3, out=sk)

    # practice makes better
    for occ, k in OCC_SKILL.items():
        m = alive & (pp.occ == occ)
        pp.skill[m, k] = np.minimum(3.0, pp.skill[m, k] + 0.05)

    # the attuned
    mz, nz = P["mage_z"], P["minor_z"]
    to_app = alive & (pp.attune >= mz) & (a >= 15) & (a < 30) & ~np.isin(pp.occ, [OCC["apprentice"], OCC["mage"]])
    pp.occ[to_app] = OCC["apprentice"]
    pp.employer[to_app] = -1
    to_master = alive & (pp.occ == OCC["apprentice"]) & (a >= 30)
    pp.occ[to_master] = OCC["mage"]
    minor = alive & (pp.attune >= nz) & (pp.attune < mz) & (a >= 18) & \
        ~np.isin(pp.occ, [OCC["healer"], OCC["battlemage"]])
    mi = np.flatnonzero(minor)
    if len(mi):
        bm = rng.random(len(mi)) < 0.4
        st = S.prov_owner[pp.prov[mi]]
        pol = S.magepol_arr[st]
        bm &= (st >= 0) & (pol < 2)
        pp.occ[mi[bm]] = OCC["battlemage"]
        pp.employer[mi[bm]] = np.where(st[bm] >= 0, [S.states[s].id if s >= 0 else -1 for s in st[bm]], -1)
        heal = mi[~bm]
        pp.occ[heal] = OCC["healer"]
        pp.employer[heal] = [S.churches[r].id for r in pp.religion[heal]]

    # old age
    old = alive & (a >= 62) & np.isin(pp.occ, [OCC["farmer"], OCC["laborer"], OCC["soldier"], OCC["bandit"],
                                                OCC["craftsman"], OCC["official"], OCC["scholar"]])
    pp.occ[old] = OCC["idle"]
    pp.employer[old] = -1
