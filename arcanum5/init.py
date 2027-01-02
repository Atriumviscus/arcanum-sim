"""The world of 1750: people, faiths, realms, churches, academies, the first firms and markets."""

import numpy as np

from . import names, nobility
from .config import GD, GOVERNMENTS, OCC, SK
from .orgs import Academy, Church, Firm, State

PALETTE = [(0.79, 0.64, 0.15), (0.42, 0.11, 0.60), (0.23, 0.43, 0.65), (0.20, 0.55, 0.35),
           (0.94, 0.42, 0.00), (0.55, 0.27, 0.07), (0.80, 0.20, 0.35), (0.10, 0.60, 0.65),
           (0.45, 0.45, 0.15), (0.35, 0.25, 0.55), (0.65, 0.50, 0.40), (0.25, 0.35, 0.25)]


def sample_ages(rng, n, P):
    ages = np.arange(0, 95)
    h = P["mortality_infant"] * np.exp(-1.0 * ages) + P["mortality_adult"] + P["mortality_old"] * np.exp(0.085 * ages)
    surv = np.concatenate([[1.0], np.exp(-np.cumsum(h * 1.3))[:-1]])
    wt = surv * np.exp(-0.004 * ages)
    return rng.choice(ages, n, p=wt / wt.sum()) + rng.random(n)


def farthest_points(T, k, rng):
    first = int(rng.integers(T.shape[0]))
    chosen = [first]
    d = T[first].copy()
    while len(chosen) < k:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, T[nxt])
    return chosen


def populate(S):
    P, rng, w, pp = S.P, S.rng, S.world, S.pp
    n = P["start_population"]
    weights = (w.fertility.ravel() + 0.03) * w.land.ravel()
    cells = rng.choice(w.W * w.H, n, p=weights / weights.sum())
    x, y = np.divmod(cells, w.H)
    prov = w.prov_map[x, y]
    ages = sample_ages(rng, n, P)
    pers = {t: rng.standard_normal(n) for t in "HEXACO"}
    religion = assign_religions(S, prov)
    pp.add(n, x=x, y=y, prov=prov, female=rng.random(n) < 0.5,
           birth=np.round(-ages * S.TPY).astype(int), attune=rng.standard_normal(n),
           ingen=rng.standard_normal(n), amb=0.45 * pers["X"] - 0.4 * pers["H"] + 0.3 * pers["C"]
           + rng.normal(0, 0.5, n), religion=religion, piety=rng.beta(4, 3, n), nutr_yr=1.0,
           house=np.arange(n), trust=np.clip(rng.normal(0.3, 0.2, n), -1, 1), **pers)
    S.age = ages
    S.next_house = n
    make_states(S)
    make_churches(S)
    occupations(S)
    families(S)
    make_academies(S)
    nobility.setup(S)
    first_firms(S)
    start_markets(S)


def assign_religions(S, prov):
    w, rng = S.world, S.rng
    R = S.P["religions"]
    hearths = farthest_points(w.T, R, rng)
    d = w.T[hearths]                       # R x provinces
    order = np.argsort(d, axis=0)
    first, second = order[0], order[min(1, R - 1)]
    S.religion_names = []
    for r in range(R):
        S.religion_names.append(names.faith_name(S.P["seed"], ("faith", r)))
    S.hearths = hearths
    p = np.asarray(prov)
    near = d[second[p], p] / np.maximum(d[first[p], p], 1e-6)
    minority = S.rng.random(len(p)) < np.clip(0.35 - 0.12 * (near - 1), 0.04, 0.35)
    return np.where(minority, second[p], first[p]).astype(np.int8)


def make_states(S):
    P, w, rng = S.P, S.world, S.rng
    K = P["realms"]
    # capitals are peopled places, far from each other (no crown rules an empty moor)
    pop = np.bincount(S.pp.prov, minlength=w.n_prov).astype(float)
    ok = np.flatnonzero(pop >= max(np.sort(pop)[-max(K * 3, 1):].min(), 0.8 * pop.mean()))
    first = int(ok[np.argmax(pop[ok])])
    seeds = [first]
    d = w.T[first].copy()
    while len(seeds) < K:
        nxt = int(ok[np.argmax(d[ok] * np.sqrt(pop[ok] / pop[ok].max()))])
        if nxt in seeds:
            break
        seeds.append(nxt)
        d = np.minimum(d, w.T[nxt])
    owner = np.argmin(w.T[seeds], axis=0)
    govs = list(P["govs_start"])[:K]
    rng.shuffle(govs)
    pp = S.pp
    for k, (seed, gov) in enumerate(zip(seeds, govs)):
        g = GOVERNMENTS[gov]
        cap_people = pp.religion[pp.prov == seed]
        rel = int(np.bincount(cap_people, minlength=P["religions"]).argmax()) if len(cap_people) else 0
        st = S.add_org(State, kind="state", name=names.place_name(P["seed"], ("realm", k)), gov=gov,
                       capital=int(seed), religion=rel, tax_rate=P["tax_rate"], serfdom=g["serfdom"],
                       schooling=g["schooling"] * P["schooling_scale"],
                       mage_policy=2 if g["mage_policy"] == "expel" else 0,
                       color=PALETTE[k % len(PALETTE)], lineage="ancient realm", cash=40.0)
        st.levers = {}
    S.prov_owner = owner.astype(np.int64)


def make_churches(S):
    for r, nm in enumerate(S.religion_names):
        c = S.add_org(Church, kind="church", name=nm, religion=r, cash=30.0)
        c.targets = {"clergy": 0}


def occupations(S):
    P, rng, pp, w = S.P, S.rng, S.pp, S.world
    n = pp.n
    ages = S.age
    adult = ages >= 16
    occ = np.full(n, OCC["child"], np.int8)
    mage = adult & (pp.attune >= P["mage_z"])
    occ[mage & (ages < 30)] = OCC["apprentice"]
    occ[mage & (ages >= 30)] = OCC["mage"]
    minor = adult & (ages >= 18) & (pp.attune >= P["minor_z"]) & (pp.attune < P["mage_z"])
    bm = minor & (rng.random(n) < 0.35)
    occ[bm] = OCC["battlemage"]
    occ[minor & ~bm] = OCC["healer"]
    rest = np.flatnonzero(adult & (occ == OCC["child"]))
    cats = list(P["occ_start"])
    probs = np.array([P["occ_start"][c] for c in cats], float)
    draw = rng.choice(len(cats), len(rest), p=probs / probs.sum())
    occ[rest] = np.array([OCC[c] for c in cats])[draw]
    # the clergy are drawn from the pious
    clergy = rest[occ[rest] == OCC["clergy"]]
    impious = clergy[pp.piety[clergy] < 0.45]
    occ[impious] = OCC["farmer"]
    old = adult & (ages >= 62) & ~np.isin(occ, [OCC["landlord"], OCC["mage"], OCC["apprentice"]])
    occ[old] = OCC["idle"]
    pp.occ[:] = occ
    # armies and officials
    for si, st in enumerate(S.states):
        mine = S.prov_owner[pp.prov] == si
        pop = int(mine.sum())
        cand = np.flatnonzero(mine & ~pp.female & (ages >= 18) & (ages <= 40) & np.isin(occ, [OCC["farmer"], OCC["idle"]]))
        k = min(len(cand), int(P["soldiers_per_capita"] * pop))
        sold = rng.choice(cand, k, replace=False)
        pp.occ[sold] = OCC["soldier"]
        pp.employer[sold] = st.id
        cand = np.flatnonzero(mine & (ages >= 20) & (ages <= 55) & np.isin(pp.occ, [OCC["farmer"], OCC["idle"]]))
        k = min(len(cand), int(P["officials_per_capita"] * pop * 0.75))
        off = rng.choice(cand, k, replace=False)
        pp.occ[off] = OCC["official"]
        pp.employer[off] = st.id
        bmi = np.flatnonzero(mine & (pp.occ == OCC["battlemage"]))
        if st.mage_policy >= 2:
            pp.occ[bmi] = OCC["healer"]
        else:
            pp.employer[bmi] = st.id
    cl = np.flatnonzero(np.isin(pp.occ, [OCC["clergy"], OCC["healer"]]))
    pp.employer[cl] = np.array([S.churches[r].id for r in pp.religion[cl]])
    for c in S.churches:
        c.targets["clergy"] = int(((pp.occ == OCC["clergy"]) & (pp.religion == c.religion)).sum())

    # schooling, skills, wealth by station
    edu_base = {"farmer": 0.4, "craftsman": 2, "laborer": 0.5, "merchant": 7, "clergy": 9, "soldier": 0.7,
                "official": 8, "scholar": 12, "technologist": 11, "landlord": 9, "apprentice": 8, "mage": 10,
                "healer": 5, "battlemage": 3, "bandit": 0.3, "idle": 0.5, "owner": 8}
    wealth_base = {"farmer": 0.8, "craftsman": 2.5, "merchant": 14, "clergy": 3, "soldier": 0.6, "official": 5,
                   "scholar": 5, "technologist": 6, "landlord": 70, "apprentice": 1, "mage": 20, "healer": 2,
                   "battlemage": 2, "bandit": 1, "idle": 0.3, "laborer": 0.5, "owner": 40}
    names_of = {v: k for k, v in OCC.items()}
    edu = np.zeros(n)
    wealth = np.zeros(n)
    for code in np.unique(pp.occ):
        m = pp.occ == code
        nm = names_of[int(code)]
        if nm == "child":
            continue
        b = edu_base.get(nm, 0.5) * P["edu_scale"]
        edu[m] = rng.poisson(b, m.sum()) if b < 3 else np.clip(rng.normal(b, 2.5, m.sum()), 0, 18)
        wb = wealth_base.get(nm, 0.5) * P["wealth_scale"]
        if nm in ("landlord", "merchant", "mage"):
            wealth[m] = wb * (rng.pareto(1.6, m.sum()) + 0.5)
        else:
            wealth[m] = wb * rng.lognormal(0, 0.6, m.sum())
    pp.edu[:] = edu
    pp.wealth[:] = wealth
    pp.iq[:] = pp.ingen + 0.06 * (pp.edu - 3) + rng.normal(0, 0.2, n)
    sk = np.clip(rng.normal(0.3, 0.15, (n, len(SK))), 0, 3)
    main = {"farmer": "farm", "craftsman": "craft", "merchant": "commerce", "clergy": "faith",
            "soldier": "martial", "official": "admin", "scholar": "scholar", "technologist": "scholar",
            "landlord": "admin", "bandit": "martial", "battlemage": "martial", "apprentice": "arcane",
            "mage": "arcane", "healer": "arcane", "laborer": "craft"}
    for nm, skn in main.items():
        m = pp.occ == OCC[nm]
        sk[m, SK[skn]] = np.clip(rng.normal(1.1, 0.3, m.sum()), 0.2, 3)
    sk[:, SK["faith"]] = np.maximum(sk[:, SK["faith"]], pp.piety)
    sk[:, SK["martial"]] += 0.2 * ~pp.female
    sk[S.age < 16] = 0
    pp.skill[:] = sk
    pp.study[:] = np.where(pp.occ == OCC["mage"], rng.uniform(5, 25, n),
                           np.where(pp.occ == OCC["apprentice"], rng.uniform(0, 8, n), 0))
    pp.loy_state[:] = np.clip(0.45 + 0.2 * np.isin(pp.occ, [OCC["soldier"], OCC["official"]])
                              + rng.normal(0, 0.15, n), 0, 1)
    # townsfolk live near the provincial capital
    urban = np.isin(pp.occ, [OCC[o] for o in ["craftsman", "merchant", "clergy", "official", "scholar",
                                               "technologist", "soldier", "landlord"]])
    ui = np.flatnonzero(urban)
    cap = w.prov_capital[pp.prov[ui]]
    cx, cy = np.divmod(cap, w.H)
    pp.x[ui] = np.clip(cx + rng.integers(-1, 2, len(ui)), 0, w.W - 1)
    pp.y[ui] = np.clip(cy + rng.integers(-1, 2, len(ui)), 0, w.H - 1)
    bad = w.prov_map[pp.x[ui], pp.y[ui]] != pp.prov[ui]
    pp.x[ui[bad]], pp.y[ui[bad]] = cx[bad], cy[bad]


def families(S):
    """Marry off the adults and give the children parents."""
    P, rng, pp = S.P, S.rng, S.pp
    ages = S.age
    n = pp.n
    stat = np.log1p(pp.wealth) + 0.08 * pp.edu
    F = np.flatnonzero(pp.female & (ages >= 16) & (ages <= 50))
    M = np.flatnonzero(~pp.female & (ages >= 18) & (ages <= 65))
    for p in range(S.world.n_prov):
        f = F[pp.prov[F] == p]
        m = M[pp.prov[M] == p]
        k = int(min(len(f), len(m)) * 0.72)
        if k == 0:
            continue
        f = rng.choice(f, k, replace=False)
        m = rng.choice(m, k, replace=False)
        f = f[np.lexsort((stat[f], pp.religion[f]))]
        m = m[np.lexsort((stat[m], pp.religion[m]))]
        pp.spouse[f] = pp.pid[m]
        pp.spouse[m] = pp.pid[f]
        pp.x[f], pp.y[f] = pp.x[m], pp.y[m]
    # landed families share a house name
    lords = np.flatnonzero(pp.occ == OCC["landlord"])
    for p in np.unique(pp.prov[lords]):
        ls = lords[pp.prov[lords] == p]
        k = max(1, len(ls) // 3)
        heads = ls[:k]
        pp.house[ls] = pp.house[heads][rng.integers(0, k, len(ls))]
    sp = pp.idx(pp.spouse)
    wives = np.flatnonzero(pp.female & (sp >= 0))
    kids = np.flatnonzero(ages < 16)
    for p in range(S.world.n_prov):
        kk = kids[pp.prov[kids] == p]
        ww = wives[pp.prov[wives] == p]
        if len(kk) == 0 or len(ww) == 0:
            continue
        mom = np.full(len(kk), -1)
        for _ in range(6):
            todo = mom < 0
            if not todo.any():
                break
            cand = ww[rng.integers(0, len(ww), todo.sum())]
            gap = ages[cand] - ages[kk[todo]]
            ok = (gap >= 16) & (gap <= 44)
            sub = np.flatnonzero(todo)
            mom[sub[ok]] = cand[ok]
        # children without a plausible mother are fostered by a family in the province
        lost = np.flatnonzero(mom < 0)
        if len(lost):
            mom[lost] = ww[rng.integers(0, len(ww), len(lost))]
        got = mom >= 0
        k, m = kk[got], mom[got]
        dad = sp[m]
        pp.mother[k] = pp.pid[m]
        pp.father[k] = pp.pid[dad]
        pp.house[k] = pp.house[dad]
        pp.religion[k] = pp.religion[m]
        pp.x[k], pp.y[k] = pp.x[m], pp.y[m]
        pp.piety[k] = np.clip(0.5 * (pp.piety[m] + pp.piety[dad]) + rng.normal(0, 0.1, len(k)), 0, 1)


def make_academies(S):
    w, pp, rng = S.world, S.pp, S.rng
    for i, (x, y) in enumerate(w.ley_sites):
        place = w.prov_names[w.prov_map[x, y]]
        S.add_org(Academy, kind="academy", name=names.academy_name(S.P["seed"], i, place),
                  site=i, cell=x * w.H + y, cash=60.0)
    mages = np.flatnonzero(np.isin(pp.occ, [OCC["apprentice"], OCC["mage"]]))
    sites = np.array(w.ley_sites)
    for i in mages:
        go = rng.random() < (0.6 if pp.occ[i] == OCC["apprentice"] else 0.35)
        if go:
            d = np.abs(sites[:, 0] - pp.x[i]) + np.abs(sites[:, 1] - pp.y[i])
            s = int(np.argmin(d))
            pp.x[i], pp.y[i] = sites[s]
            pp.prov[i] = w.prov_map[sites[s][0], sites[s][1]]


def first_firms(S):
    P, w, pp, rng = S.P, S.world, S.pp, S.rng
    pop = np.bincount(pp.prov, minlength=w.n_prov)
    order = np.argsort(-pop)

    def owner_in(p):
        c = np.flatnonzero((pp.prov == p) & np.isin(pp.occ, [OCC["merchant"], OCC["landlord"]]))
        if len(c) == 0:
            return -1
        i = c[np.argmax(pp.wealth[c])]
        if pp.occ[i] == OCC["merchant"]:
            pp.occ[i] = OCC["owner"]
        return int(i)

    def hire(f, k):
        cand = np.flatnonzero((pp.prov == f.prov) & np.isin(pp.occ, [OCC["farmer"], OCC["idle"]])
                              & (S.age >= 16) & (S.age < 55))
        k = min(k, len(cand))
        if k <= 0:
            return
        h = rng.choice(cand, k, replace=False)
        pp.occ[h] = OCC["laborer"]
        pp.employer[h] = f.id
        pp.x[h], pp.y[h] = divmod(f.cell, w.H)

    for p in order[: int(len(order) * P["first_workshops"])]:
        st = S.prov_owner[p]
        if GOVERNMENTS[S.states[st].gov]["factories"] == "banned":
            continue
        o = owner_in(p)
        cap = int(4 + pop[p] / 120)
        f = S.add_org(Firm, kind="firm", name=f"{w.prov_names[p]} workshop", owner=int(pp.pid[o]) if o >= 0 else -1,
                      owner_state=st if o < 0 else -1, sector="workshop", prov=int(p),
                      cell=int(w.prov_capital[p]), capacity=cap, wage=1.3, cash=30.0)
        hire(f, int(cap * 0.7))
    for d in np.flatnonzero(w.dep_known):
        kind = ["iron", "coal", "gold"][w.dep_kind[d]]
        if rng.random() > P["first_mines"]:
            continue
        p = int(w.dep_prov[d])
        o = owner_in(p)
        cap = int(rng.integers(4, 9))
        f = S.add_org(Firm, kind="firm", name=f"{w.prov_names[p]} {kind} mine", owner=int(pp.pid[o]) if o >= 0 else -1,
                      owner_state=S.prov_owner[p] if o < 0 else -1, sector=kind, prov=p,
                      cell=int(w.dep_cell[d]), deposit=int(d), capacity=cap, wage=1.4, cash=25.0)
        w.dep_mine[d] = f.id
        hire(f, int(cap * 0.8))


def start_markets(S):
    P, w, pp = S.P, S.world, S.pp
    n_prov = w.n_prov
    adult = S.age >= 16
    need = np.bincount(pp.prov, np.where(adult, 1.0, 0.6), minlength=n_prov)
    pop = np.bincount(pp.prov, minlength=n_prov).astype(float)
    TPY = S.TPY
    S.stock[:, GD["food"]] = need * 0.55
    S.stock[:, GD["fuel"]] = 0.25 * pop * 0.4
    iron_need = np.zeros(n_prov)
    for f in S.firms:
        if f.sector == "workshop":
            iron_need[f.prov] += f.capacity * 0.7 * P["workshop_output"] * 0.05
    S.stock[:, GD["iron"]] = 1.0 + iron_need * 0.4
    S.stock[:, GD["goods"]] = 0.12 * pop
    S.dem_ema[:, GD["food"]] = need / TPY
    S.dem_ema[:, GD["fuel"]] = 0.25 * pop / TPY
    S.dem_ema[:, GD["iron"]] = 0.05 + iron_need / TPY
    S.dem_ema[:, GD["goods"]] = 0.05 * pop / TPY
    S.M[:] = 2.0 * need * P["base_price"]["food"] + 30
    farm = (pp.occ == OCC["farmer"])
    pp.store[farm] = 1.2
    pp.fstore[farm] = 0.2
    # calibrate farm productivity so 1750 harvests feed everyone with a margin
    far = np.flatnonzero((pp.occ == OCC["farmer"]) & (S.age >= 14))
    cell = pp.x[far].astype(np.int64) * w.H + pp.y[far]
    wt = 0.7 + 0.3 * np.clip(pp.skill[far, SK["farm"]], 0, 2)
    L = np.bincount(cell, wt, minlength=w.W * w.H)
    base = (w.fertility.ravel() * np.power(np.maximum(L, 1e-9), P["farm_exponent"]))[L > 0].sum()
    S.farm_A = P["food_surplus"] * need.sum() / base
    wood = (S.world.wood.ravel()[cell]).sum()
    crafts = int((pp.occ == OCC["craftsman"]).sum()) * P["craft_output"] * 0.12
    works = sum(f.capacity for f in S.firms if f.sector == "workshop") * P["workshop_output"] * 0.1
    S.wood_rate = 1.1 * (0.25 * pop.sum() + crafts + works) / max(wood, 1e-9)
