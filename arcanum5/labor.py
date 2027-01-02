"""Who does what. Once a year some people reconsider their work, young people enter the labor
market, employers lay off or hire, and households move toward better prospects.

Each chooser compares what each option paid people like them last year (plus taste: the pious
lean toward the church, the aggressive toward soldiering, the dishonest and desperate toward
banditry). Jobs with a fixed number of places go to the most competent applicants."""

import numpy as np

from .config import OCC, SK

OPTIONS = ["farmer", "craftsman", "merchant", "firm", "soldier", "official", "clergy", "scholar",
           "technologist", "bandit", "idle", "servant"]
OP = {o: i for i, o in enumerate(OPTIONS)}
LIMITED = ["firm", "soldier", "official", "clergy", "scholar", "technologist"]
SWITCHABLE = [OCC[o] for o in ["farmer", "laborer", "craftsman", "merchant", "soldier", "official", "clergy",
                               "scholar", "technologist", "bandit", "idle", "servant"]]
OPT_OCC = {"farmer": OCC["farmer"], "craftsman": OCC["craftsman"], "merchant": OCC["merchant"],
           "firm": OCC["laborer"], "soldier": OCC["soldier"], "official": OCC["official"],
           "clergy": OCC["clergy"], "scholar": OCC["scholar"], "technologist": OCC["technologist"],
           "bandit": OCC["bandit"], "idle": OCC["idle"], "servant": OCC["servant"]}
OPT_OCC_INV = {v: OP[k] for k, v in OPT_OCC.items() if k not in ("idle",)}


def yearly(S):
    layoffs(S)
    choose(S)
    migrate(S)


def tech_score(S, idx):
    pp = S.pp
    mo, fa = S.kin_mother[idx], S.kin_father[idx]
    techy = [OCC["technologist"], OCC["owner"], OCC["scholar"]]
    par = (fa >= 0) & np.isin(pp.occ[np.maximum(fa, 0)], techy) | (mo >= 0) & np.isin(pp.occ[np.maximum(mo, 0)], techy)
    return pp.iq[idx] + 0.12 * pp.edu[idx] + 0.5 * par + 0.25 * pp.O[idx]


def layoffs(S):
    pp = S.pp
    emp = np.flatnonzero(pp.alive & (pp.employer >= 0))
    if len(emp) == 0:
        return
    dead_org = np.array([not o.alive for o in S.orgs] + [True])
    gone = emp[dead_org[pp.employer[emp]]]
    _release(S, gone)
    emp = np.flatnonzero(pp.alive & (pp.employer >= 0))
    order = np.argsort(pp.employer[emp], kind="stable")
    emp = emp[order]
    org = pp.employer[emp]
    bounds = np.searchsorted(org, np.arange(len(S.orgs) + 1))
    for o in S.orgs:
        if not o.alive:
            continue
        members = emp[bounds[o.id]:bounds[o.id + 1]]
        if len(members) == 0:
            continue
        if o.kind == "firm":
            workers = members[pp.occ[members] == OCC["laborer"]]
            excess = len(workers) - o.capacity
            if excess > 0:
                _release(S, workers[np.argsort(pp.skill[workers, SK["craft"]])[:excess]])
            techs = members[pp.occ[members] == OCC["technologist"]]
            excess = len(techs) - max(1, o.capacity // 8)
            if excess > 0:
                _release(S, techs[:excess])
        elif o.kind in ("state", "church", "house"):
            for occ_name, skill in (("soldier", "martial"), ("official", "admin"), ("clergy", "faith"),
                                    ("scholar", "scholar")):
                tgt = o.targets.get(occ_name) if hasattr(o, "targets") else None
                if tgt is None:
                    continue
                grp = members[(pp.occ[members] == OCC[occ_name]) & (pp.levy[members] < 0)]
                excess = len(grp) - int(tgt)
                if excess > 0:
                    out = grp[np.argsort(pp.skill[grp, SK[skill]])[:excess]]
                    _release(S, out)
                    if occ_name == "soldier":
                        S.discharged += len(out)


def _release(S, idx):
    pp = S.pp
    if len(idx) == 0:
        return
    pp.employer[idx] = -1
    keep = np.isin(pp.occ[idx], [OCC["healer"], OCC["battlemage"], OCC["apprentice"], OCC["mage"]])
    pp.occ[idx[~keep]] = OCC["idle"]


def expected_income(S):
    """What each option paid last year, by province."""
    pp, P = S.pp, S.P
    n_prov = S.world.n_prov
    adult = pp.alive & (S.age >= 16)
    table = np.zeros((n_prov, len(OPTIONS)))
    glob_mean = {}
    for opt in ["farmer", "craftsman", "merchant", "servant"]:
        m = adult & (pp.occ == OPT_OCC[opt])
        tot = np.bincount(pp.prov[m], pp.last_income[m], minlength=n_prov)
        cnt = np.bincount(pp.prov[m], minlength=n_prov)
        g = pp.last_income[m].mean() if m.any() else (0.4 if opt == "servant" else 1.0)
        glob_mean[opt] = g
        table[:, OP[opt]] = np.where(cnt >= 3, tot / np.maximum(cnt, 1), g)
    # people judge a trade by what it has paid over some years, not by last year alone (one good
    # harvest doesn't fill the villages, one bad one doesn't empty them): this damps the swings
    # between glut and dearth that follow when everyone chases last year's price
    own = [OP[o] for o in ("farmer", "craftsman", "merchant", "servant")]
    ema = getattr(S, "inc_ema", None)
    if ema is None or ema.shape != table[:, own].shape:
        ema = table[:, own].copy()
    else:
        ema = 0.82 * ema + 0.18 * table[:, own]
    S.inc_ema = ema
    table[:, own] = ema
    # firm jobs: best wage on offer in the province
    best = np.zeros(n_prov)
    best_t = np.zeros(n_prov)
    S.vac_firm = np.zeros(n_prov, int)
    S.vac_tech = np.zeros(n_prov, int)
    counts, techs = S.emp_counts_now()
    for f in S.firms:
        if not f.alive:
            continue
        workers = counts[f.id] - techs[f.id]
        f.vacancies = max(0, f.capacity - workers)
        if f.vacancies > 0:
            S.vac_firm[f.prov] += f.vacancies
            best[f.prov] = max(best[f.prov], f.wage * getattr(f, "paid_frac", 1.0))
        want_t = max(1, f.capacity // 8) - techs[f.id]
        if want_t > 0 and f.sector == "workshop":
            S.vac_tech[f.prov] += want_t
            best_t[f.prov] = max(best_t[f.prov], f.wage * 2.2)
    table[:, OP["firm"]] = best
    table[:, OP["technologist"]] = best_t
    arrears = S.arr_of_state("arrears")[S.prov_owner]
    c = S.cpi
    table[:, OP["soldier"]] = P["soldier_wage"] * c * (1 - arrears)
    table[:, OP["official"]] = P["official_wage"] * c * (1 - arrears)
    table[:, OP["clergy"]] = P["clergy_wage"] * c
    table[:, OP["scholar"]] = P["scholar_wage"] * c * (1 - arrears)
    bandits = adult & (pp.occ == OCC["bandit"])
    bcnt = np.bincount(pp.prov[bandits], minlength=n_prov)
    loot = S.bandit_income_prov / np.maximum(bcnt, 1)
    guess = 0.6 * table[:, OP["farmer"]] * (1 - S.control) + 0.2 * S.coin
    table[:, OP["bandit"]] = np.where(bcnt >= 2, loot, guess)
    table[:, OP["idle"]] = 0.05 * S.coin
    return table


def choose(S):
    pp, P, rng = S.pp, S.P, S.rng
    a = S.age
    alive = pp.alive
    entering = alive & (a >= 16) & (pp.occ == OCC["child"])
    idle = alive & (a >= 16) & (a < 62) & (pp.occ == OCC["idle"])
    switch = alive & (a >= 16) & (a < 55) & np.isin(pp.occ, SWITCHABLE) & (rng.random(pp.n) < P["switch_rate"]) \
        & (pp.levy < 0)
    ch = np.flatnonzero(entering | idle | switch)
    if len(ch) == 0:
        return
    table = expected_income(S)
    p = pp.prov[ch].astype(np.int64)
    st = S.prov_owner[p]
    k = len(ch)
    U = table[p].copy() * (1 + 0.15 * rng.standard_normal((k, len(OPTIONS))))
    elig = np.ones((k, len(OPTIONS)), bool)
    sk = pp.skill[ch]
    male = ~pp.female[ch]
    elig[:, OP["craftsman"]] = sk[:, SK["craft"]] >= 0.35
    # a trader needs a head for it and a stock to start with: his own, or his family's (a merchant's
    # son trades on his father's capital long before he inherits it)
    hh = S.hh if S.hh is not None and len(S.hh) == pp.n else None
    means = pp.wealth[ch] if hh is None else np.bincount(hh, np.maximum(pp.wealth, 0) * pp.alive,
                                                            minlength=pp.n)[hh[ch]]
    elig[:, OP["merchant"]] = (sk[:, SK["commerce"]] >= 0.5) & (means >= 3 * S.cpi)
    elig[:, OP["firm"]] = S.vac_firm[p] > 0
    vac_s, vac_o, vac_sch = S.state_vacancies()
    # lords take on retainers at their seats, as the crown takes on soldiers
    vac_h = np.zeros(S.world.n_prov, int)
    cnt_emp = np.bincount(pp.employer[pp.alive & (pp.employer >= 0) & (pp.occ == OCC["soldier"]) & (pp.levy < 0)],
                          minlength=len(S.orgs) + 1)
    house_vac = {}
    for h in S.houses:
        if h.alive and h.revolt < 0:
            v = int(h.targets.get("soldier", 0)) - int(cnt_emp[h.id])
            if v > 0:
                house_vac[h.id] = v
                vac_h[h.seat] += v
    elig[:, OP["soldier"]] = male & (a[ch] >= 18) & (a[ch] <= 40) & ((vac_s[st] > 0) | (vac_h[p] > 0))
    elig[:, OP["official"]] = (pp.edu[ch] >= 4) & (vac_o[st] > 0)
    vac_c = S.church_vacancies()
    elig[:, OP["clergy"]] = (pp.piety[ch] >= 0.55) & (pp.edu[ch] >= 2) & (vac_c[pp.religion[ch]] > 0)
    elig[:, OP["scholar"]] = (pp.edu[ch] >= 8) & (vac_sch[st] > 0)
    tscore = tech_score(S, ch)
    elig[:, OP["technologist"]] = (tscore >= S.P["tech_threshold"]) & (S.vac_tech[p] > 0)
    # serfs are tied to the land: farming, the army, the church or the woods
    serf = S.serf_arr[st] & (pp.occ[ch] == OCC["farmer"])
    for opt in ["craftsman", "merchant", "firm", "official", "scholar", "technologist"]:
        elig[serf, OP[opt]] = False
    disp = (-pp.H[ch] - pp.A[ch] - pp.C[ch]) / 3
    u = S.coin                      # tastes are weighed in the money of the day
    U[:, OP["clergy"]] += u * 1.0 * (pp.piety[ch] - 0.5)
    U[:, OP["soldier"]] += u * (0.3 * sk[:, SK["martial"]] - 0.2 * pp.A[ch])
    U[:, OP["bandit"]] += u * (1.2 * disp - 1.6 - 1.5 * S.control[p] + 0.3 * np.minimum(pp.griev[ch], 2))
    U[:, OP["scholar"]] += u * 0.3 * pp.O[ch]
    U[:, OP["technologist"]] += u * 0.4 * pp.O[ch]
    U[:, OP["farmer"]] += u * (0.25 * np.minimum(sk[:, SK["farm"]], 1.5) - 0.1 * pp.O[ch])
    U[:, OP["merchant"]] += u * 0.2 * pp.X[ch]
    # the landless sons of noble houses go to the wars, the church or the court, not to the plough
    nob = pp.noble[ch]
    for opt, bonus in (("soldier", 0.8), ("clergy", 0.5), ("official", 0.6), ("scholar", 0.3)):
        U[nob, OP[opt]] += u * bonus
    for opt in ("farmer", "servant", "firm", "craftsman"):
        U[nob, OP[opt]] -= u * 1.0
    # people stick with what they know: skills, contacts and a place in the village are not
    # thrown away for a small gain
    cur = np.array([OPT_OCC_INV.get(int(o), -1) for o in pp.occ[ch]])
    has = cur >= 0
    U[np.flatnonzero(has), cur[has]] *= np.where(cur[has] == OP["farmer"], 1.3, 1.15)   # land most of all
    U[~elig] = -np.inf
    choice = U.argmax(1)

    hired = np.zeros(k, bool)
    final = np.full(k, -1)
    comp = {"firm": sk[:, SK["craft"]] + 0.3 * pp.iq[ch], "technologist": tscore,
            "soldier": sk[:, SK["martial"]], "official": sk[:, SK["admin"]] + 0.2 * pp.iq[ch],
            "clergy": sk[:, SK["faith"]], "scholar": sk[:, SK["scholar"]] + 0.3 * pp.iq[ch]}
    employer = np.full(k, -1)
    for opt in LIMITED:
        want = np.flatnonzero(choice == OP[opt])
        if len(want) == 0:
            continue
        order = want[np.argsort(-comp[opt][want])]
        if opt in ("firm", "technologist"):
            for f in sorted([f for f in S.firms if f.alive], key=lambda f: -f.wage):
                slots = f.vacancies if opt == "firm" else max(0, max(1, f.capacity // 8) - S.emp_tech_now[f.id])
                if opt == "technologist" and f.sector != "workshop":
                    slots = 0
                if slots <= 0:
                    continue
                cand = order[(p[order] == f.prov) & ~hired[order]][:slots]
                hired[cand] = True
                employer[cand] = f.id
                final[cand] = OP[opt]
                if opt == "firm":
                    f.vacancies -= len(cand)
        elif opt in ("soldier", "official", "scholar"):
            vac = {"soldier": vac_s, "official": vac_o, "scholar": vac_sch}[opt]
            for si, state in enumerate(S.states):
                if not state.alive or vac[si] <= 0:
                    continue
                cand = order[(st[order] == si) & ~hired[order]][:int(vac[si])]
                hired[cand] = True
                employer[cand] = state.id
                final[cand] = OP[opt]
            if opt == "soldier":
                for h in S.houses:
                    v = house_vac.get(h.id, 0)
                    if v <= 0:
                        continue
                    cand = order[(p[order] == h.seat) & ~hired[order]][:v]
                    hired[cand] = True
                    employer[cand] = h.id
                    final[cand] = OP[opt]
                    pp.patron[ch[cand]] = h.leader
                    pp.loy_patron[ch[cand]] = 0.6
        elif opt == "clergy":
            for r, church in enumerate(S.churches):
                if vac_c[r] <= 0:
                    continue
                cand = order[(pp.religion[ch][order] == r) & ~hired[order]][:int(vac_c[r])]
                hired[cand] = True
                employer[cand] = church.id
                final[cand] = OP[opt]
    # everyone else takes their best open option
    rest = np.flatnonzero(~hired)
    U2 = U[rest].copy()
    for opt in LIMITED:
        U2[:, OP[opt]] = -np.inf
    final[rest] = U2.argmax(1)

    old_occ = pp.occ[ch].copy()
    new_occ = np.array([OPT_OCC[OPTIONS[c]] for c in range(len(OPTIONS))])[final]
    changed = (new_occ != old_occ) | hired
    idx = ch[changed]
    pp.occ[idx] = new_occ[changed]
    pp.employer[idx] = employer[changed]
    # move to the workplace
    w = S.world
    for opt in ("firm", "technologist"):
        sel = changed & (final == OP[opt])
        for i, e in zip(ch[sel], employer[sel]):
            f = S.orgs[e]
            pp.x[i], pp.y[i] = divmod(f.cell, w.H)
    urban_jobs = np.isin(final, [OP["merchant"], OP["craftsman"], OP["official"], OP["scholar"],
                                 OP["clergy"], OP["soldier"]])
    sel = ch[changed & urban_jobs]
    cap = w.prov_capital[pp.prov[sel]]
    jx, jy = np.divmod(cap, w.H)
    pp.x[sel] = np.clip(jx + rng.integers(-1, 2, len(sel)), 0, w.W - 1)
    pp.y[sel] = np.clip(jy + rng.integers(-1, 2, len(sel)), 0, w.H - 1)
    bad = w.prov_map[pp.x[sel], pp.y[sel]] != pp.prov[sel]
    pp.x[sel[bad]], pp.y[sel[bad]] = jx[bad], jy[bad]
    went_farming = ch[changed & (final == OP["farmer"]) & (old_occ != OCC["farmer"])]
    S.place_farmers(went_farming)
    S.jobs_changed = len(idx)


def migrate(S):
    """Households weigh moving to a neighboring province (or a gold rush) against staying."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    hh = S.hh if S.hh is not None and len(S.hh) == pp.n else np.arange(pp.n)
    heads = np.flatnonzero(pp.alive & (hh == np.arange(pp.n)) & (S.age >= 18))
    if len(heads) == 0:
        return
    st = S.prov_owner[pp.prov[heads]]
    serf = S.serf_arr[st] & (pp.occ[heads] == OCC["farmer"])
    famine = pp.nutr_yr[heads] < 0.8
    prob = P["migration_rate"] * (0.5 + 0.5 * np.clip(pp.O[heads] + 1, 0, 2)) * (1 + 4 * famine)
    prob = np.where(serf, prob * 0.1, prob)
    movers = heads[rng.random(len(heads)) < prob]
    if len(movers) == 0:
        return
    farm_inc = np.bincount(pp.prov[pp.alive & (pp.occ == OCC["farmer"])],
                           pp.last_income[pp.alive & (pp.occ == OCC["farmer"])], minlength=w.n_prov)
    farm_cnt = np.bincount(pp.prov[pp.alive & (pp.occ == OCC["farmer"])], minlength=w.n_prov)
    adults = np.bincount(pp.prov[pp.alive & (S.age >= 16)], minlength=w.n_prov)
    farm_mean = farm_inc / np.maximum(farm_cnt, 1)
    land_per = w.prov_fert / np.maximum(farm_cnt, 1)
    wages = np.zeros(w.n_prov)
    for f in S.firms:
        if f.alive and f.vacancies > 0:
            wages[f.prov] = max(wages[f.prov], f.wage)
    food_p = S.price[:, 0]
    appeal = (farm_mean + 0.8 * np.log1p(land_per * 4) + 0.6 * wages + 2.0 * S.rush
              - 0.6 * (food_p / max(S.cpi, 1e-6) - 1) - 1.5 * (1 - S.control) * S.violence_rate_prov * 100)
    dest = np.full(len(movers), -1)
    gain = np.zeros(len(movers))
    for j, i in enumerate(movers):
        here = pp.prov[i]
        cands = list(w.prov_adj[here]) + [int(c) for c in np.flatnonzero(S.rush > 0.2)]
        if not cands:
            continue
        cands = np.array(cands)
        g = appeal[cands] - appeal[here] - 0.03 * w.T[here, cands] - 0.4
        b = int(np.argmax(g))
        if g[b] > 0:
            dest[j], gain[j] = cands[b], g[b]
    ok = dest >= 0
    movers, dest = movers[ok], dest[ok]
    if len(movers) == 0:
        return
    mover_dest = np.full(pp.n, -1)
    mover_dest[movers] = dest
    members = np.flatnonzero(pp.alive & (mover_dest[hh] >= 0))
    d = mover_dest[hh[members]]
    pp.prov[members] = d
    # leaving a job behind
    keep_job = np.isin(pp.occ[members], [OCC["apprentice"], OCC["mage"], OCC["healer"], OCC["battlemage"],
                                         OCC["landlord"], OCC["owner"], OCC["child"]])
    lose = members[~keep_job & (pp.occ[members] != OCC["farmer"])]
    pp.employer[lose] = -1
    pp.occ[lose] = OCC["idle"]
    cap = w.prov_capital[d]
    pp.x[members], pp.y[members] = np.divmod(cap, w.H)
    farmers = members[pp.occ[members] == OCC["farmer"]]
    S.place_farmers(farmers)
    rush = members[S.rush[pp.prov[members]] > 0.2]
    S.migrants_year += len(members)
    S.log.count("migration", len(members))
