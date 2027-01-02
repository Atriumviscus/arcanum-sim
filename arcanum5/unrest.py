"""Moods, crime, banditry and crowds.

Nothing here declares a riot or a rebellion. Each person carries grievance (slow: hunger relative
to what they're used to, injustice, persecution, unpaid wages, violence by the state), anger
(fast: a bread-price spike, a relative killed, a massacre nearby) and fear. Each has a personal
threshold: the share of people around them who must already be out before they join
(Granovetter's threshold model). Instigators with thresholds below zero start; others join as
the share around them rises; cascades either fizzle or sweep a town. What the crowd then does,
and whether soldiers fire on it, decides what kind of event it turns out to be. That is only
classified later, from the record."""

import numpy as np

from . import social
from .config import GD, ID, OCC, SK, TR
from .demography import kill
from .economy import credit_income
from .orgs import Band
from .world import box_sum

FOOD = GD["food"]


def tick(S):
    beliefs(S)
    crime(S)
    banditry(S)
    crowds(S)


# ---------------------------------------------------------------- beliefs
def beliefs(S):
    pp, P, w = S.pp, S.P, S.world
    a = S.age
    alive = pp.alive
    adult = alive & (a >= 16)
    n = pp.n
    st = S.prov_owner[pp.prov]
    cell = pp.x.astype(np.int64) * w.H + pp.y
    # hedonic adaptation: expectations drift toward what people have
    pp.expect[adult] += 0.04 * (pp.living[adult] - pp.expect[adult])
    dep = np.maximum(0, pp.expect - pp.living)
    pers = np.array([s.persecutes for s in S.states] + [-1])[st]
    state_rel = np.array([s.religion for s in S.states] + [-1])[st]
    persecuted = pp.religion == pers
    minority = (pp.religion != state_rel) & (st >= 0)
    serf = S.serf_arr[st] & (pp.occ == OCC["farmer"])
    jobless = (pp.occ == OCC["idle"]) & (a < 62)
    unpaid = S.unpaid if len(S.unpaid) == n else np.zeros(n, bool)
    violence = S.state_violence.ravel()[cell]
    harm = S.mage_harm.ravel()[cell]
    tax = S.tax_rate_arr[st]
    g = (0.15 * dep + 0.2 * persecuted + 0.03 * minority + 0.04 * serf + 0.06 * jobless + 0.12 * unpaid
         + 0.4 * np.minimum(violence, 2) + 0.3 * np.minimum(harm, 2) + 0.4 * np.maximum(0, tax - 0.15)
         + 0.08 * (pp.nutr < 0.75))
    pp.griev[adult] = np.clip(pp.griev[adult] * 0.94 + g[adult], 0, 5)
    # trust in the state relaxes toward what people experience: protection, food, fair treatment
    ctl = S.control[pp.prov]
    target = (0.15 + 0.45 * (ctl - 0.5) + 0.35 * (np.minimum(pp.nutr, 1) - 0.85) + 0.1 * (pp.religion == state_rel)
              - 0.5 * persecuted - 0.6 * np.minimum(violence, 1) - 0.3 * unpaid - 0.25 * np.maximum(0, pp.griev - 0.8)
              - 0.6 * np.maximum(0, tax - 0.15) - 0.4 * (st < 0))
    pp.trust[adult] += 0.05 * (np.clip(target[adult], -1, 1) - pp.trust[adult])
    nb = social.spread(S, pp.trust)
    pp.trust[adult] += 0.06 * (nb[adult] - pp.trust[adult])
    np.clip(pp.trust, -1, 1, out=pp.trust)
    civ = adult & ~np.isin(pp.occ, [OCC["soldier"], OCC["official"], OCC["battlemage"]])
    pp.loy_state[civ] += 0.1 * (0.5 + 0.5 * pp.trust[civ] - pp.loy_state[civ])
    srv = adult & np.isin(pp.occ, [OCC["soldier"], OCC["official"], OCC["battlemage"]])
    pp.loy_state[srv] += 0.05 * (0.6 + 0.4 * pp.trust[srv] - pp.loy_state[srv]) - 0.08 * unpaid[srv]
    np.clip(pp.loy_state, 0, 1, out=pp.loy_state)
    # anger: fast, from shocks
    pp.anger *= 0.45
    shock = S.price[:, FOOD] / np.maximum(S.price_ref, 1e-6) - 1
    S.price_ref = 0.85 * S.price_ref + 0.15 * S.price[:, FOOD]
    # a jump in the price of bread enrages those for whom bread is most of the budget. Ernst Engel's
    # law: the poorer the household, the larger the share of income spent on food. In 1790 a
    # labourer's family spent half its income or more on bread alone; by 1950 a fifth on all food,
    # and bread riots had passed into history.
    poor = adult & (pp.wealth < 3 * S.cpi) & (pp.store < 0.3)
    sp = np.clip((shock[pp.prov] - 0.2) / 0.3, 0, 2)
    food_share = S.price[pp.prov, FOOD] / np.maximum(pp.last_income + 0.1 * S.cpi, 1e-6)
    bite = np.clip((food_share - 0.25) / 0.35, 0, 1)
    pp.anger[poor] += 0.6 * sp[poor] * bite[poor]
    pp.anger[adult] += 0.5 * np.minimum(violence[adult], 2) + 0.4 * np.minimum(harm[adult], 2)
    np.clip(pp.anger, 0, 3, out=pp.anger)
    pp.fear *= 0.85
    pp.fear[adult] += 0.3 * np.minimum(violence[adult], 2)
    np.clip(pp.fear, 0, 2, out=pp.fear)
    pp.happy = np.clip(2 * (pp.living - pp.expect) + 0.15 * pp.X - 0.15 * pp.E + 0.2 * pp.piety * (dep > 0), -2, 2)
    S.state_violence *= 0.8
    S.mage_harm *= 0.85
    # how restless each province is, and each state
    act = np.bincount(pp.prov[adult & (pp.active > 0)], minlength=w.n_prov) / np.maximum(S.pop_prov, 1)
    S.unrest_prov = 0.8 * S.unrest_prov + 0.2 * act * 20
    for si, s in enumerate(S.states):
        if s.alive:
            m = S.prov_owner == si
            s.unrest_level = float(S.unrest_prov[m].mean()) if m.any() else 0.0


# ---------------------------------------------------------------- crime
def crime(S):
    """Individual violence: disposition (low agreeableness, conscientiousness and honesty) times
    situation (anger, no capable guardian nearby, a local culture of settling scores)."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    a = S.age
    adult = pp.alive & (a >= 16) & (a < 70)
    idx = np.flatnonzero(adult)
    if len(idx) == 0:
        return
    disp = (-pp.A[idx] - pp.C[idx] - pp.H[idx]) / 3
    ctl = S.control[pp.prov[idx]]
    young_male = (~pp.female[idx]) & (a[idx] < 35)
    # Norbert Elias's 'civilizing process': schooling and the habits of a commercial, interdependent
    # society build self-control; Manuel Eisner found homicide fell thirty-fold in Europe as they spread
    z = (1.3 * disp + 0.9 * np.minimum(pp.anger[idx], 2) + 1.2 * (1 - ctl) + 0.9 * S.honor[pp.prov[idx]]
         + 0.6 * young_male + 0.3 * (pp.occ[idx] == OCC["bandit"]) - 0.12 * np.minimum(pp.edu[idx], 8)
         - 0.4 * np.clip(pp.trust[idx], 0, 1))
    p = P["homicide_base"] / S.TPY * np.exp(z - 1.0)
    att = idx[rng.random(len(idx)) < p]
    if len(att) == 0:
        return
    # each attacker finds someone in the same place
    cell = pp.x.astype(np.int64) * w.H + pp.y
    order = idx[np.argsort(cell[idx], kind="stable")]
    sc = cell[order]
    lo = np.searchsorted(sc, cell[att], "left")
    hi = np.searchsorted(sc, cell[att], "right")
    vic = order[lo + (rng.random(len(att)) * (hi - lo)).astype(np.int64)]
    ok = vic != att
    att, vic = att[ok], vic[ok]
    # guns make assaults deadlier; surgeons and hospitals (the health lever) save more of the wounded
    own = S.prov_owner[pp.prov[att]]
    lethal = P["kill_share"] * S.lever_arr("firearms")[own] ** 0.3 / np.sqrt(S.lever_arr("health")[own])
    dies = rng.random(len(att)) < lethal
    dead = kill(S, vic[dies], cause="homicide")
    pp.kills[att[dies]] += 1
    hurt = vic[~dies]
    pp.trauma[hurt, TR["assault"]] = np.minimum(pp.trauma[hurt, TR["assault"]] + 1, 250)
    pp.anger[hurt] += 0.5
    pp.trust[hurt] -= 0.05
    S.homicides_prov += np.bincount(pp.prov[dead], minlength=w.n_prov)
    # justice where the state reaches
    caught = att[dies][rng.random(int(dies.sum())) < 0.6 * S.control[pp.prov[att[dies]]]]
    kill(S, caught, cause="justice")
    hp = np.bincount(pp.prov[dead], minlength=w.n_prov) / np.maximum(S.pop_prov, 1) * 1e4
    S.honor = np.clip(S.honor * 0.995 + 0.02 * hp * (1 - S.control) - 0.003 * S.control, 0, 1.5)
    S.violence_rate_prov = 0.9 * S.violence_rate_prov + 0.1 * hp / 1e4


# ---------------------------------------------------------------- bandits
def banditry(S):
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    n_prov = w.n_prov
    b = np.flatnonzero(pp.alive & (pp.occ == OCC["bandit"]))
    loot = S.loot_by_prov.copy()
    S.loot_by_prov[:] = 0
    if len(b) == 0:
        return
    gangs(S, b)
    strength = S.bandit_strength
    ctl = S.control
    # robbery of the locals where the law is thin
    take_rate = 0.004 * strength / np.maximum(S.pop_prov, 1) * (1 - ctl) * 50
    adult = np.flatnonzero(pp.alive & (S.age >= 16) & (pp.occ != OCC["bandit"]))
    victims = adult[rng.random(len(adult)) < np.clip(take_rate[pp.prov[adult]], 0, 0.2)]
    stolen = np.maximum(pp.wealth[victims], 0) * 0.3
    pp.wealth[victims] -= stolen
    pp.trauma[victims, TR["assault"]] = np.minimum(pp.trauma[victims, TR["assault"]] + 1, 250)
    pp.trust[victims] -= 0.04
    loot += np.bincount(pp.prov[victims], stolen, minlength=n_prov)
    cnt = np.bincount(pp.prov[b], minlength=n_prov)
    credit_income(S, b, loot[pp.prov[b]] / np.maximum(cnt[pp.prov[b]], 1), tax=False, tithe=False)
    S.bandit_income_prov += loot
    rob = np.bincount(pp.prov[victims], minlength=n_prov)
    for p in np.flatnonzero(rob >= 3):
        S.log.act("raid", int(p), n=int(rob[p]), org=int(S.gang_of_prov.get(int(p), -1)))
    # the garrison hunts them
    g = S.garrison
    hunt = np.clip(0.06 * g / (g + strength + 1) * ctl, 0, 0.3)
    hit = b[rng.random(len(b)) < hunt[pp.prov[b]]]
    if len(hit):
        dead = kill(S, hit[rng.random(len(hit)) < 0.5], cause="justice")
        for p in np.unique(pp.prov[hit]):
            k = int((pp.prov[hit] == p).sum())
            S.log.act("skirmish", int(p), n=k, deaths=int((pp.prov[dead] == p).sum()) if len(dead) else 0)
        caught = hit[pp.alive[hit]]
        pp.occ[caught] = OCC["idle"]
        pp.party[caught] = -1


def gangs(S, b):
    """Bandits band together under the boldest of them."""
    pp = S.pp
    S.gang_of_prov = {}
    for g in S.bands:
        if g.alive and g.goal == "loot":
            S.gang_of_prov[g.prov] = g.id
    loose = b[pp.party[b] < 0]
    for p in np.unique(pp.prov[loose]):
        here = loose[pp.prov[loose] == p]
        gid = S.gang_of_prov.get(int(p))
        if gid is None:
            if len(here) < 3:
                continue
            boss = here[np.argmax(pp.skill[here, SK["martial"]] + 0.5 * pp.X[here] - 0.3 * pp.A[here])]
            g = S.add_org(Band, kind="band", name=f"the {S.world.prov_names[p]} band", goal="loot",
                          prov=int(p), leader=int(pp.pid[boss]))
            g.started_tick = S.tick
            gid = g.id
            S.gang_of_prov[int(p)] = gid
            S.remember(g.leader)
        pp.party[here] = gid


# ---------------------------------------------------------------- crowds
def crowds(S):
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    a = S.age
    pp.active[:] = np.where(pp.active == 3, 3, 0)
    adult = pp.alive & (a >= 16) & (a < 66)
    cell = pp.x.astype(np.int64) * w.H + pp.y
    ncell = w.W * w.H
    Gn = np.clip(pp.griev / 2.5, 0, 1.5)
    An = np.clip(pp.anger, 0, 2)
    mot = Gn + 0.8 * An
    eligible = adult & (mot > 0.5) & ~np.isin(pp.occ, [OCC["soldier"], OCC["official"], OCC["battlemage"]]) \
        & (pp.active != 3)
    if not eligible.any():
        return
    deter = np.clip(S.garrison / (0.02 * S.pop_prov + 1), 0, 1.5)
    rep = np.array([getattr(s, "repression_memory", 0.0) for s in S.states] + [0.0])[S.prov_owner]
    party = (pp.party >= 0) & (pp.active != 3)
    organized = np.zeros(pp.n, bool)
    if party.any():
        is_party = np.array([o.kind == "band" and o.goal == "revolution" for o in S.orgs] + [False])
        organized = party & is_party[pp.party]
    theta = (0.68 + 0.12 * pp.A + 0.10 * pp.C + 0.06 * pp.E - 0.08 * pp.X + 0.35 * pp.loy_state
             + 0.4 * pp.fear - 0.45 * An - 0.25 * Gn + 0.5 * deter[pp.prov] * (0.5 + rep[pp.prov])
             - 0.2 * organized)
    active = eligible & (theta <= 0)
    if not active.any():
        return
    nadult = np.bincount(cell[adult], minlength=ncell)
    for _ in range(4):
        fc = np.bincount(cell[active], minlength=ncell) / np.maximum(nadult, 1)
        fn = social.spread(S, active.astype(np.float32))
        f = 0.6 * fc[cell] + 0.4 * fn
        new = eligible & (theta <= f)
        if (new == active).all():
            break
        active = new
    cnt = np.bincount(cell[active], minlength=ncell)
    crowd_cell = (cnt >= P["crowd_min"]) & (cnt >= P["crowd_share"] * nadult)
    part = active & crowd_cell[cell]
    if not part.any():
        return
    cells = np.flatnonzero(crowd_cell)
    anger_c = np.bincount(cell[part], pp.anger[part], minlength=ncell)[cells] / cnt[cells]
    mean_A = np.bincount(cell[part], pp.A[part], minlength=ncell)[cells] / cnt[cells]
    labor_c = np.bincount(cell[part], (pp.occ[part] == OCC["laborer"]), minlength=ncell)[cells] / cnt[cells]
    violent = (anger_c > 1.0) | ((anger_c > 0.6) & (mean_A < -0.3))
    pid_cell = np.full(ncell, 0, np.int8)
    pid_cell[cells[violent]] = 2
    pid_cell[cells[~violent]] = 1
    pp.active[part] = pid_cell[cell[part]]
    # what the crowds do
    by_prov = {}
    for c, v, lab in zip(cells, violent, labor_c):
        p = int(w.prov_map.ravel()[c])
        x, y = divmod(int(c), w.H)
        members = np.flatnonzero(part & (cell == c))
        kind = "strike" if lab > 0.5 and not v else ("riot" if v else "protest")
        deaths = 0
        if v:
            deaths = riot_actions(S, c, p, members)
        org = int(np.bincount(pp.party[members][pp.party[members] >= 0]).argmax()) if (pp.party[members] >= 0).any() else -1
        S.log.act(kind, p, n=len(members), deaths=deaths, x=x, y=y, org=org)
        by_prov.setdefault(p, []).append((c, members, v))
        if kind == "strike":
            for f in S.firms:
                if f.alive and f.cell == c:
                    f.condition *= 0.9
                    f.cash -= f.capacity * f.wage / S.TPY * 0.5
    for p, crowds_here in by_prov.items():
        respond(S, p, crowds_here)


def riot_actions(S, c, p, members):
    """A violent crowd takes bread, smashes machines, or turns on mages or a minority."""
    pp, rng, w = S.pp, S.rng, S.world
    deaths = 0
    n = len(members)
    hungry = pp.nutr[members].mean() < 0.85 or (S.price[p, FOOD] > 1.4 * S.price_ref[p])
    if hungry:
        take = min(S.stock[p, FOOD] * 0.15, n * 0.4)
        S.stock[p, FOOD] -= take
        hh = S.hh[members] if S.hh is not None and len(S.hh) == pp.n else members
        np.add.at(pp.store, hh, take / n)
        S.log.count("bread riot")
    # machine-breaking where jobs are short
    jobless = (pp.occ[members] == OCC["idle"]).mean() + (pp.occ[members] == OCC["craftsman"]).mean()
    for f in S.firms:
        if f.alive and f.cell == c and f.mechanization > 0.2 and jobless > 0.3:
            f.condition = max(0.0, f.condition - 0.35)
            S.log.count("machine breaking")
    # the rich of the place are looted
    here = np.flatnonzero(pp.alive & (pp.x == c // w.H) & (pp.y == c % w.H) & (pp.wealth > 10))
    if len(here):
        loot = pp.wealth[here] * 0.1
        pp.wealth[here] -= loot
        np.add.at(pp.wealth, members, loot.sum() / n)
    # mages who've harmed people here are attacked
    if S.mage_harm.ravel()[c] > 0.6 and pp.anger[members].mean() > 0.9:
        mages = np.flatnonzero(pp.alive & np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]])
                               & (pp.x == c // w.H) & (pp.y == c % w.H))
        rng.shuffle(mages)
        fought = 0
        for m in mages:
            live_m = members[pp.alive[members]]
            if len(live_m) < 0.7 * n or fought >= 3:
                break                       # the crowd has broken and fled, or the rest hide
            if pp.power[m] < 1.5 and rng.random() < 0.4:
                kill(S, np.array([m]), cause="lynching")
                deaths += 1
                S.log.act("lynching", p, n=n, deaths=1, x=c // w.H, y=c % w.H, actor=int(pp.pid[m]))
            elif pp.power[m] >= 1.5:
                fought += 1
                k = min(len(live_m), int(1 + 1.5 * pp.power[m]))
                vict = rng.choice(live_m, k, replace=False)
                k = len(kill(S, vict, cause="magic"))
                deaths += k
                S.mage_harm.ravel()[c] += 1.0
                pp.trauma[members, TR["magic"]] = np.minimum(pp.trauma[members, TR["magic"]] + 1, 250)
                live = members[pp.alive[members]]
                pp.fear[live] = np.minimum(pp.fear[live] + 1.0, 3.0)   # terror: the survivors scatter
                S.log.act("massacre", p, n=n, deaths=k, x=c // w.H, y=c % w.H, actor=int(pp.pid[m]))
                flee_mage(S, m)
    # zealots turn on the minority
    st = S.prov_owner[p]
    if st >= 0:
        zeal = (pp.ideology[members] == ID["zealot"]).mean() + (S.states[st].persecutes >= 0) * 0.3
        maj = np.bincount(pp.religion[members]).argmax()
        others = np.flatnonzero(pp.alive & (pp.x == c // w.H) & (pp.y == c % w.H) & (pp.religion != maj))
        if zeal > 0.3 and len(others):
            k = max(1, int(len(others) * 0.08))
            vict = rng.choice(others, min(k, len(others)), replace=False)
            kill(S, vict, cause="pogrom")
            deaths += len(vict)
            flee = others[pp.alive[others]]
            pp.trauma[flee, TR["displaced"]] = np.minimum(pp.trauma[flee, TR["displaced"]] + 1, 250)
            pp.griev[flee] += 1.0
            S.log.act("pogrom", p, n=n, deaths=len(vict), x=c // w.H, y=c % w.H)
    return deaths


def flee_mage(S, m):
    """A mage who has fought off a mob does not stay to face the next one: they take refuge
    at the nearest academy, or leave the province."""
    pp, w, rng = S.pp, S.world, S.rng
    here = int(pp.x[m]) * w.H + int(pp.y[m])
    acs = [a for a in S.academies if a.alive and a.cell != here]
    if acs:
        d = [abs(a.cell // w.H - pp.x[m]) + abs(a.cell % w.H - pp.y[m]) for a in acs]
        c = acs[int(np.argmin(d))].cell
    else:
        p = int(rng.integers(0, w.n_prov))
        c = int(rng.choice(w.prov_cells[p]))
    pp.x[m], pp.y[m] = divmod(int(c), w.H)
    pp.prov[m] = w.prov_map.ravel()[c]


def respond(S, p, crowds_here):
    """The state answers: concessions, or soldiers. Each soldier decides whether to obey."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    si = S.prov_owner[p]
    if si < 0:
        return
    st = S.states[si]
    r = S.pp.one(st.leader)
    A = float(pp.A[r]) if r >= 0 else 0.0
    H = float(pp.H[r]) if r >= 0 else 0.0
    from .config import GOVERNMENTS
    total = sum(len(m) for _, m, _ in crowds_here)
    any_riot = any(v for _, _, v in crowds_here)
    pr = GOVERNMENTS[st.gov]["repression"] - 0.2 * A - 0.12 * H + 0.2 * any_riot - 0.25
    if rng.random() > np.clip(pr, 0.05, 0.95):
        # concession: lighter taxes for a while, grain from the state's stores
        st.tax_rate = max(0.04, st.tax_rate - 0.005)
        members = np.concatenate([m for _, m, _ in crowds_here])
        pp.griev[members] *= 0.85
        pp.trust[members] += 0.05
        S.log.count("concession")
        return
    # the crown's soldiers in the province, and the retainers of lords who still answer to it
    sol = np.flatnonzero(pp.alive & (pp.occ == OCC["soldier"]) & (pp.prov == p)
                         & (S.side_of_org[pp.employer] == si) & (pp.active != 3))
    if len(sol) == 0:
        return
    Gs = np.clip(pp.griev[sol] / 2.5, 0, 1.5)
    unpaid = S.unpaid[sol] if len(S.unpaid) == pp.n else np.zeros(len(sol), bool)
    crowd_rel = np.bincount(np.concatenate([pp.religion[m] for _, m, _ in crowds_here])).argmax()
    same = pp.religion[sol] == crowd_rel
    z = 4 * (pp.loy_state[sol] - 0.35) - 1.2 * Gs - 1.0 * unpaid - 0.3 * same + 0.3 * pp.C[sol]
    obey = rng.random(len(sol)) < 1 / (1 + np.exp(-z))
    refuse = sol[~obey]
    if len(refuse) > 0.3 * len(sol) and len(refuse) >= 3:
        pp.loy_state[refuse] -= 0.2
        joiners = refuse[rng.random(len(refuse)) < 0.4]
        pp.active[joiners] = 2
        S.log.act("mutiny", p, n=len(refuse))
        S.mutinies += 1
    force = float(((0.5 + pp.skill[sol[obey], SK["martial"]])).sum()) * S.lever_arr("military")[si] ** 0.5
    if force <= 0:
        return
    deaths_total = 0
    for c, members, v in crowds_here:
        share = len(members) / total
        lethal = P["repression_lethality"] * S.lever_arr("firearms")[si] ** 0.5 * (1.5 if v else 0.6)
        k = int(min(len(members) * 0.35, force * share * lethal * rng.uniform(0.5, 1.5)))
        if k > 0:
            vict = rng.choice(members, k, replace=False)
            kill(S, vict, cause="repression")
            deaths_total += k
        S.state_violence.ravel()[c] += 0.4 + 0.15 * k
        pp.fear[members] += 0.4
        pp.active[members[pp.alive[members]]] = 0
        S.log.act("repression", p, n=len(members), deaths=k, x=c // w.H, y=c % w.H, org=st.id)
    st.repression_memory = min(1.5, getattr(st, "repression_memory", 0.0) * 0.9 + 0.1 + 0.02 * deaths_total)


# ---------------------------------------------------------------- yearly
def yearly(S):
    ideologies(S)
    parties(S)
    for s in S.states:
        s.repression_memory = getattr(s, "repression_memory", 0.0) * 0.85


IDEOLOGY_SEEDS = {"liberal": 0.12, "socialist": 0.25, "zealot": 0.0, "traditionalist": 0.0, "arcanist": 0.0}


def ideologies(S):
    """Ideas spread through people who are open to them and know someone who holds them."""
    pp, rng = S.pp, S.rng
    a = S.age
    adult = pp.alive & (a >= 16)
    idx = np.flatnonzero(adult)
    if len(idx) == 0:
        return
    st = S.prov_owner[pp.prov[idx]]
    lit = pp.edu[idx] >= 3
    Gn = np.clip(pp.griev[idx] / 2.5, 0, 1.5)
    occ = pp.occ[idx]
    gov = np.array([s.gov for s in S.states] + ["none"])[st]
    voice = np.isin(gov, ["Council", "Commune"])
    pers = np.array([s.persecutes for s in S.states] + [-1])[st]
    state_rel = np.array([s.religion for s in S.states] + [-1])[st]
    aff = {
        "traditionalist": 0.8 * pp.piety[idx] + 0.3 * (a[idx] > 40) + 0.3 * np.isin(occ, [OCC["farmer"], OCC["landlord"]])
                          + 0.2 * pp.trust[idx] - 0.2 * pp.O[idx],
        "liberal": lit * (0.6 * np.isin(occ, [OCC["merchant"], OCC["owner"], OCC["technologist"], OCC["craftsman"],
                                              OCC["scholar"]]) + 0.3 * pp.O[idx] + pp.edu[idx] / 12 + 0.3 * ~voice),
        "socialist": lit * (0.9 * (occ == OCC["laborer"]) + 0.5 * Gn + pp.edu[idx] / 14 - 0.2 * pp.piety[idx]
                            + 0.2 * (occ == OCC["idle"])),
        "zealot": pp.piety[idx] - 0.3 * pp.O[idx] + 1.0 * (pp.religion[idx] == pers) + 0.3 * (pp.religion[idx] != state_rel)
                  - pp.edu[idx] / 15 - 0.5,
        "arcanist": 1.0 * np.isin(occ, [OCC["mage"], OCC["apprentice"]]) * (pp.H[idx] < 0.3)
                    + 0.4 * (pp.attune[idx] > S.P["minor_z"]),
    }
    best = np.zeros(len(idx), np.int8)
    best_p = np.zeros(len(idx))
    for name, af in aff.items():
        k = ID[name]
        expo = social.spread(S, (pp.ideology == k).astype(np.float32))[idx]
        p = 0.03 * np.clip(af, 0, 2) * (0.05 + 3 * expo)
        better = p > best_p
        best[better] = k
        best_p[better] = p[better]
    # new ideas appear where conditions are ripe
    for si, s in enumerate(S.states):
        if not s.alive:
            continue
        mine = st == si
        if mine.sum() < 50:
            continue
        for name, lit_need in IDEOLOGY_SEEDS.items():
            k = ID[name]
            have = (pp.ideology[idx[mine]] == k).sum()
            if have == 0 and lit[mine].mean() >= lit_need and rng.random() < 0.15:
                cand = np.flatnonzero(mine & (aff[name] > 0.8))
                if len(cand):
                    j = idx[rng.choice(cand)]
                    pp.ideology[j] = k
                    pp.ideo[j] = 1.0
                    if name in ("liberal", "socialist"):
                        S.log.note("idea", f"{name.capitalize()} ideas take root in {s.name}.", state=si, ideology=name)
    adopt = rng.random(len(idx)) < best_p
    j = idx[adopt & (best != pp.ideology[idx])]
    weak = pp.ideo[j] < 0.5
    pp.ideology[j[weak]] = best[adopt & (best != pp.ideology[idx])][weak]
    pp.ideo[j[weak]] = 0.6
    same = idx[adopt & (best == pp.ideology[idx])]
    pp.ideo[same] = np.minimum(1.5, pp.ideo[same] + 0.1)
    pp.ideo[idx] *= 0.97
    lapsed = idx[pp.ideo[idx] < 0.15]
    pp.ideology[lapsed] = 0


def parties(S):
    """When enough people hold an idea and educated, ambitious people find no place among the
    elite, someone founds a movement: the vanguard."""
    pp, rng = S.pp, S.rng
    a = S.age
    adult = pp.alive & (a >= 16)
    st_of = S.prov_owner[pp.prov]
    elite_occ = [OCC["official"], OCC["owner"], OCC["landlord"], OCC["mage"], OCC["scholar"], OCC["clergy"]]
    for si, s in enumerate(S.states):
        if not s.alive:
            continue
        mine = adult & (st_of == si)
        nm = int(mine.sum())
        if nm < 50:
            continue
        aspir = mine & (pp.edu >= 9) & (pp.amb > 0.4) & ~np.isin(pp.occ, elite_occ) & ~pp.notable
        places = (mine & np.isin(pp.occ, elite_occ)).sum() + 1
        s.elite_overproduction = float(aspir.sum() / places)
        for name in ["liberal", "socialist", "zealot", "arcanist", "traditionalist"]:
            k = ID[name]
            # a traditionalist wants the realm as it always was: a king in a kingdom, a council in
            # an old republic
            old_form = getattr(s, "gov_start", "Monarchy")
            target_gov = {"liberal": "Council", "socialist": "Commune", "zealot": "Theocracy", "arcanist": "Mage-ruled",
                          "traditionalist": old_form if old_form in ("Monarchy", "Council", "Theocracy") else "Monarchy"}[name]
            if name == "traditionalist" and s.gov in ("Monarchy", "Theocracy") and target_gov in ("Monarchy", "Theocracy"):
                continue
            if s.gov == target_gov:
                continue
            fol = mine & (pp.ideology == k)
            share = fol.sum() / nm
            exists = any(b.alive and b.goal == "revolution" and b.ideology == name and b.target == si for b in S.bands)
            if exists or share < 0.04:
                continue
            if rng.random() > 0.25 * (0.5 + s.elite_overproduction):
                continue
            cand = np.flatnonzero(fol & (pp.edu >= 6))
            if len(cand) == 0:
                continue
            score = pp.edu[cand] / 10 + pp.amb[cand] + 0.5 * pp.X[cand] + 0.5 * pp.rep[cand] + 0.5 * aspir[cand]
            lead = cand[np.argmax(score)]
            title = {"liberal": "Reform League", "socialist": "Workers' Union", "zealot": "Brotherhood of the Faith",
                     "arcanist": "Circle of the Ascendant", "traditionalist": "Loyal Restoration"}[name]
            b = S.add_org(Band, kind="band", name=f"the {s.name} {title}", goal="revolution", ideology=name,
                          prov=int(pp.prov[lead]), target=si, leader=int(pp.pid[lead]))
            b.started_tick = S.tick
            pp.notable[lead] = True
            S.remember(b.leader)
            S.log.note("party", f"{S.name(b.leader)} founds {b.name} ({name}).", state=si, org=b.id)
    # members join their movement
    for b in S.bands:
        if not b.alive or b.goal != "revolution":
            continue
        k = ID[b.ideology]
        cand = np.flatnonzero(adult & (st_of == b.target) & (pp.ideology == k) & (pp.party < 0)
                              & (pp.ideo > 0.5))
        join = cand[rng.random(len(cand)) < 0.2 * (1 - np.clip(pp.fear[cand], 0, 1))]
        pp.party[join] = b.id
        members = int((pp.party == b.id).sum())
        b.peak = max(b.peak, members)
        lead = pp.one(b.leader)
        if lead < 0:
            m = np.flatnonzero(pp.alive & (pp.party == b.id))
            if len(m) == 0:
                b.alive = False
                b.ended = S.year
                continue
            nl = m[np.argmax(pp.edu[m] / 10 + pp.amb[m] + 0.5 * pp.X[m])]
            b.leader = int(pp.pid[nl])
            S.remember(b.leader)
        if members == 0 and S.year - b.founded > 5:
            b.alive = False
            b.ended = S.year
