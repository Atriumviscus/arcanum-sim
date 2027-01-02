"""The economy's slow side, once a year: firms grow, shrink or go bankrupt; entrepreneurs found new
ones based on last year's prices (so everyone builds in a boom and the glut arrives together);
deposits are found by accident or by prospectors; gold strikes start rushes; weather and plagues
are drawn for the coming year."""

import numpy as np

from .config import GD, GOVERNMENTS, OCC, SK
from .economy import credit_income, invest_spend
from .orgs import Firm
from .world import box_sum

FOOD, FUEL, IRON, GOOD = GD["food"], GD["fuel"], GD["iron"], GD["goods"]
SECTOR_GOOD = {"iron": IRON, "coal": FUEL, "workshop": GOOD}


def yearly(S):
    dealer_payouts(S)
    firms_yearly(S)
    entrepreneurs(S)
    discovery(S)
    nature(S)
    fields(S)


def dealer_payouts(S):
    """Profitable province markets pay their merchants; broke ones get topped up by them."""
    pp = S.pp
    n = S.world.n_prov
    turnover = (S.dem_ema * S.price).sum(1) * S.TPY
    target = 0.5 * turnover + 15
    mer = np.flatnonzero(pp.alive & (pp.occ == OCC["merchant"]))
    cnt = np.bincount(pp.prov[mer], minlength=n)
    payout = np.where(S.M > target, 0.5 * (S.M - target), 0.0)
    S.M -= payout
    if len(mer):
        credit_income(S, mer, (payout * (cnt > 0))[pp.prov[mer]] / np.maximum(cnt[pp.prov[mer]], 1))
    # where no merchant lives, the market's takings go to the shopkeepers: the better-off locals
    for p in np.flatnonzero((payout > 0) & (cnt == 0)):
        here = np.flatnonzero(pp.alive & (pp.prov == p) & (S.age >= 20))
        if len(here) == 0:
            S.M[p] += payout[p]
            continue
        top = here[np.argsort(-pp.wealth[here])[:5]]
        credit_income(S, top, np.full(len(top), payout[p] / len(top)))
    low = S.M < 0.2 * target
    rich_any = pp.alive & (pp.wealth > 20 * S.cpi) & (S.age >= 20)
    for p in np.flatnonzero(low):
        m = mer[pp.prov[mer] == p]
        if len(m) == 0:
            # no merchants: the wealthiest locals put up the money to keep the market going
            here = np.flatnonzero(rich_any & (pp.prov == p))
            m = here[np.argsort(-pp.wealth[here])[:5]]
        if len(m) == 0:
            continue
        give = np.minimum(0.15 * np.maximum(pp.wealth[m], 0), (0.5 * target[p] - S.M[p]) / len(m))
        give = np.maximum(give, 0)
        pp.wealth[m] -= give
        S.M[p] += give.sum()


def owner_row(S, f):
    if f.owner < 0:
        return -1
    return S.pp.one(f.owner)


def firms_yearly(S):
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    counts, techs = S.emp_counts_now()
    for f in S.firms:
        if not f.alive:
            continue
        workers = counts[f.id] - techs[f.id]
        o = owner_row(S, f)
        if f.owner >= 0 and o < 0:
            o = inherit_firm(S, f)
        profit = getattr(f, "rev_year", 0.0)
        f.rev_year = 0.0
        f.profit_hist.append(profit)
        f.profit_hist = f.profit_hist[-5:]
        wage_bill = max(workers, 1) * f.wage
        # dividends
        if f.cash > 2 * wage_bill:
            div = 0.4 * (f.cash - 2 * wage_bill)
            f.cash -= div
            if o >= 0:
                credit_income(S, np.array([o]), np.array([div]))
            elif f.owner_state >= 0 and S.states[f.owner_state].alive:
                S.states[f.owner_state].cash += div
        capital = f.capacity * S.capj
        optimism = 1.0
        if o >= 0:
            optimism = 1 + 0.25 * pp.X[o] - 0.15 * pp.E[o]
        depleted = f.deposit >= 0 and w.dep_amount[f.deposit] < 0.03 * w.dep_init[f.deposit]
        if profit > 0.06 * capital / max(optimism, 0.3) and f.vacancies == 0 and not depleted:
            add = max(1, int(f.capacity * 0.2))
            cost = add * S.capj
            if f.cash > cost:
                f.cash -= cost
                f.capacity += add
                invest_spend(S, f.prov, cost)
            elif o >= 0 and pp.wealth[o] > cost * 1.5:
                pp.wealth[o] -= cost
                f.capacity += add
                invest_spend(S, f.prov, cost)
        if len(f.profit_hist) >= 2 and f.profit_hist[-1] < 0 and f.profit_hist[-2] < 0:
            f.capacity = max(1, int(f.capacity * 0.75))
            f.losses += 1
        if f.cash < -1.5 * wage_bill or depleted or (workers == 0 and f.capacity <= 2) or f.losses >= 4:
            close_firm(S, f, "depleted" if depleted else "bankrupt")
            continue
        if f.vacancies > 0:
            f.wage = min(6.0 * S.cpi, f.wage * 1.05)
        elif profit < 0:
            f.wage = max(0.7 * S.cpi, f.wage * 0.96)
        if f.sector == "workshop":
            lev = S.levers_of_prov(f.prov)
            target = max(0.0, np.log(lev["industry"]) * 1.2)
            f.mechanization += 0.3 * (target - f.mechanization)
        f.condition = min(1.0, f.condition + 0.25 * min(1, workers / max(f.capacity, 1)))


def inherit_firm(S, f):
    pp = S.pp
    kids = np.flatnonzero(pp.alive & ((pp.mother == f.owner) | (pp.father == f.owner)) & (S.age >= 16))
    if len(kids):
        h = kids[np.argmax(S.age[kids])]
        f.owner = int(pp.pid[h])
        if pp.occ[h] not in (OCC["landlord"], OCC["mage"], OCC["apprentice"]):
            pp.occ[h] = OCC["owner"]
            pp.employer[h] = -1
        return int(h)
    buyers = np.flatnonzero(pp.alive & (pp.prov == f.prov) & (pp.wealth > 20) & (S.age >= 20))
    if len(buyers):
        b = buyers[np.argmax(pp.wealth[buyers])]
        price = min(pp.wealth[b] * 0.3, f.capacity * S.capj * 0.5)
        pp.wealth[b] -= price
        f.cash += price              # the purchase price recapitalizes the works
        f.owner = int(pp.pid[b])
        return int(b)
    st = S.prov_owner[f.prov]
    f.owner = -1
    f.owner_state = int(st)
    return -1


def close_firm(S, f, why):
    f.alive = False
    f.ended = S.year
    if f.deposit >= 0:
        S.world.dep_mine[f.deposit] = -1
    S.firm_closures += 1
    S.log.count("bankruptcy" if why == "bankrupt" else "mine exhausted", 1)
    S.log.firm_death(f, why)


def realized_returns(S):
    """What firms of each sector actually earned per job last year, by province and by realm.
    Entrepreneurs look at their neighbours' books, not just at price lists."""
    n, ns = S.world.n_prov, len(S.states) + 1
    secs = ["workshop", "iron", "coal", "gold"]
    tot_p = {s: np.zeros(n) for s in secs}
    cnt_p = {s: np.zeros(n) for s in secs}
    tot_s = {s: np.zeros(ns) for s in secs}
    cnt_s = {s: np.zeros(ns) for s in secs}
    for f in S.firms:
        if not f.alive or not f.profit_hist:
            continue
        r = f.profit_hist[-1] / max(f.capacity, 1) / S.capj
        tot_p[f.sector][f.prov] += r
        cnt_p[f.sector][f.prov] += 1
        o = S.prov_owner[f.prov]
        tot_s[f.sector][o] += r
        cnt_s[f.sector][o] += 1
    S._realized = (tot_p, cnt_p, tot_s, cnt_s)


def margin_estimate(S, p, sector, d=-1):
    P = S.P
    lev = S.levers_of_prov(p)
    price = S.price_last[p]
    if sector == "workshop":
        mech = max(0.0, np.log(lev["industry"]) * 1.2)
        out = P["workshop_output"] * lev["industry"] * min(1.0, S.work_fill[p])   # can it get coal and iron?
        inputs = out * (0.03 * price[IRON] + 0.1 * price[FUEL]) * (1 + 0.5 * mech)
        rev = out * price[GOOD]
    else:
        w = S.world
        out = P["mine_output"][sector] * lev["mine"] / w.dep_diff[d]
        rev = out * (P["gold_value"] if sector == "gold" else price[SECTOR_GOOD[sector]])
        inputs = 0.0
    wage = 1.4 * S.cpi
    theory = (rev - inputs - wage) / S.capj
    real = getattr(S, "_realized", None)
    if real is None:
        return theory
    tot_p, cnt_p, tot_s, cnt_s = real
    if cnt_p[sector][p] > 0:
        seen = tot_p[sector][p] / cnt_p[sector][p]
    else:
        o = S.prov_owner[p]
        if cnt_s[sector][o] == 0:
            return theory
        seen = tot_s[sector][o] / cnt_s[sector][o]
    return 0.3 * theory + 0.7 * seen


def entrepreneurs(S):
    """People with money and a nose for profit start firms where last year's prices look good."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    cand = np.flatnonzero(pp.alive & (S.age >= 25) & (S.age <= 62) & (pp.wealth >= P["entrepreneur_wealth"] * S.coin)
                          & ((pp.skill[:, SK["commerce"]] >= 0.7) | (pp.skill[:, SK["craft"]] >= 1.0)
                             | np.isin(pp.occ, [OCC["technologist"], OCC["owner"], OCC["merchant"], OCC["landlord"]])))
    if len(cand) == 0:
        return
    cand = cand[rng.random(len(cand)) < 0.12]
    realized_returns(S)
    for i in cand[:120]:
        p = int(pp.prov[i])
        st = S.prov_owner[p]
        if st < 0:
            continue
        rule = GOVERNMENTS[S.states[st].gov]["factories"]
        if rule in ("banned", "state"):
            continue
        if rule == "charter" and rng.random() > 0.45:
            continue
        options = [("workshop", -1)]
        realm_p = np.flatnonzero(S.prov_owner == st)
        cheap = realm_p[np.argsort(S.price_last[realm_p, FUEL] + 0.25 * S.price_last[realm_p, IRON])[:3]]
        for q in cheap:
            if q != p:
                options.append(("workshop@", int(q)))
        realm = S.prov_owner[w.dep_prov] == st
        known = np.flatnonzero(realm & w.dep_known & (w.dep_mine < 0)
                               & (w.dep_public | (w.dep_finder == S.states[st].id)))
        options += [(["iron", "coal", "gold"][w.dep_kind[d]], int(d)) for d in known]
        best, best_m = None, -1
        for sec, d in options:
            if sec == "workshop@":
                mp = d
                m = margin_estimate(S, mp, "workshop") - 0.004 * w.T[p, mp]
            else:
                mp = p if d < 0 else int(w.dep_prov[d])
                m = margin_estimate(S, mp, sec, d) - (0.004 * w.T[p, mp] if d >= 0 else 0)
            if sec.startswith("workshop"):
                same = sum(1 for f in S.firms if f.alive and f.prov == mp and f.sector == "workshop")
                m -= 0.03 * same
            if m > best_m:
                best, best_m = (sec, d), m
        optimism = 1 + 0.3 * pp.X[i] - 0.2 * pp.E[i] + 0.1 * pp.O[i]
        if best is None or best_m * optimism < 0.15:
            continue
        sec, d = best
        if sec == "workshop@":
            sec, p, d = "workshop", d, -1
        invest = 0.4 * pp.wealth[i]
        cap = int(np.clip(invest / S.capj, 3, 40))
        cost = cap * S.capj
        pp.wealth[i] -= cost
        cell = int(w.prov_capital[p]) if d < 0 else int(w.dep_cell[d])
        if d >= 0:
            p = int(w.dep_prov[d])
        invest_spend(S, p, cost * 0.75)
        nm = f"{S.name(int(pp.pid[i])).split()[-1]} {'works' if sec == 'workshop' else sec + ' mine'}"
        f = S.add_org(Firm, kind="firm", name=nm, owner=int(pp.pid[i]), sector=sec, prov=p, cell=cell,
                      deposit=d, capacity=cap, wage=0.75 * S.cpi, cash=cost * 0.25)
        if d >= 0:
            w.dep_mine[d] = f.id
        if pp.occ[i] in (OCC["merchant"], OCC["craftsman"], OCC["technologist"], OCC["farmer"], OCC["idle"]):
            pp.occ[i] = OCC["owner"]
            pp.employer[i] = -1
        S.firm_foundings += 1
    # communes found state works where goods are dear
    for si, st in enumerate(S.states):
        if not st.alive or GOVERNMENTS[st.gov]["factories"] != "state" or st.cash < 60 * S.coin:
            continue
        provs = np.flatnonzero(S.prov_owner == si)
        if len(provs) == 0:
            continue
        p = int(provs[np.argmax(S.price_last[provs, GOOD])])
        cap = 15
        st.cash -= cap * S.capj
        invest_spend(S, p, cap * S.capj - 20.0 * S.coin)
        f = S.add_org(Firm, kind="firm", name=f"{w.prov_names[p]} people's works", owner=-1, owner_state=si,
                      sector="workshop", prov=p, cell=int(w.prov_capital[p]), capacity=cap, wage=0.8 * S.cpi,
                      cash=20.0 * S.coin)
        S.firm_foundings += 1


def discovery(S):
    """Deposits turn up by accident where people work the land, or when prospectors look for them."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    hidden = np.flatnonzero(~w.dep_known)
    if len(hidden) == 0:
        return
    cell = pp.x.astype(np.int64) * w.H + pp.y
    workers = np.bincount(cell[pp.alive & (S.age >= 14)], minlength=w.W * w.H)
    near = box_sum(workers.reshape(w.W, w.H), 1).ravel()
    k = near[w.dep_cell[hidden]]
    lev = S.lever_arr("prospecting")[S.prov_owner[w.dep_prov[hidden]]]
    prob = 1 - np.exp(-0.004 * k * (0.3 + w.dep_vis[hidden]) * lev)
    found = hidden[rng.random(len(hidden)) < prob]
    for d in found:
        reveal(S, int(d), finder=-1, public=True)
    # states and the rich send out prospectors
    for si, st in enumerate(S.states):
        if not st.alive or st.cash < 40:
            continue
        provs = np.flatnonzero(S.prov_owner == si)
        lev = st.levers.get("prospecting", 1.0)
        for p in provs[rng.random(len(provs)) < 0.03 * lev]:
            cand = np.flatnonzero((w.dep_prov == p) & ~w.dep_known)
            if len(cand):
                st.cash -= 5
                invest_spend(S, p, 5.0)
                reveal(S, int(rng.choice(cand)), finder=st.id, public=rng.random() < 0.5)
    for d in np.flatnonzero(w.dep_known & ~w.dep_public):
        if rng.random() < 0.4:
            w.dep_public[d] = True
            if w.dep_kind[d] == 2:
                start_rush(S, int(d))


def reveal(S, d, finder, public):
    w = S.world
    w.dep_known[d] = True
    w.dep_public[d] = public
    w.dep_finder[d] = finder
    w.dep_found_year[d] = S.year
    kind = ["iron", "coal", "gold"][w.dep_kind[d]]
    S.log.discovery(d, kind, finder)
    if public and kind == "gold":
        start_rush(S, d)


def start_rush(S, d):
    w = S.world
    p = int(w.dep_prov[d])
    S.rush[p] = max(S.rush[p], 0.5 + w.dep_init[d] / 90)
    S.log.rush(d)


def nature(S):
    """Forests regrow; next year's weather; plagues."""
    P, rng, w = S.P, S.rng, S.world
    w.wood += 0.025 * (w.forest_cap - w.wood)
    n = w.n_prov
    local = rng.standard_normal(n)
    regional = np.array([local[list(w.prov_adj[p])].mean() if w.prov_adj[p] else 0 for p in range(n)])
    S.weather = np.exp(0.07 * local + 0.09 * regional)
    if rng.random() < 0.06:
        c = int(rng.integers(n))
        hit = w.T[c] < 14
        S.weather[hit] *= rng.uniform(0.45, 0.7)
        S.log.drought(c, np.flatnonzero(hit))
    S.rush *= 0.85
    # epidemics: dense, well-connected places catch them; survivors are immune for a while
    pp = S.pp
    pop = np.bincount(pp.prov[pp.alive], minlength=n).astype(float)
    dens = pop / np.maximum(w.prov_area, 1)
    trade = S.trade_flow.sum(0) + S.trade_flow.sum(1)
    ns = len(S.states)
    own = S.prov_owner
    tbs = np.zeros((ns, ns))
    ok = own >= 0
    if ok.any():
        np.add.at(tbs, (own[:, None].repeat(n, 1)[np.ix_(ok, ok)].ravel(), own[None, :].repeat(n, 0)[np.ix_(ok, ok)].ravel()),
                  S.trade_flow[np.ix_(ok, ok)].ravel())
    tot = tbs.sum(1, keepdims=True)
    S.trade_by_state = tbs / np.maximum(tot, 1e-9)
    S.trade_year = S.trade_flow.copy()
    S.trade_flow[:] = 0
    risk = (0.006 + 0.01 * np.clip(dens / 15, 0, 2) + 0.01 * np.clip(trade / (trade.mean() + 1e-9), 0, 3) / 3)
    risk *= 1 - S.immunity / 20
    S.immunity = np.maximum(0, S.immunity - 1)
    S.epidemic = np.ones(n)
    hl = S.lever_arr("health")[S.prov_owner]
    if P.get("plague"):
        # the plague came back every ten or twenty years for three centuries after 1348, along the
        # trade routes, and killed a tenth or a third of a town each time. Quarantine, cordons and
        # cleaner towns (the health lever) ended it, place by place
        # the ordinary fevers and fluxes of crowded places, as ever
        out = np.flatnonzero(rng.random(n) < risk / hl ** 0.5)
        for p in out:
            S.epidemic[p] = rng.uniform(1.4, 2.2)
            S.immunity[p] = max(S.immunity[p], 8)
        # and the plague: it arrives in a port or a market town and travels the roads from there,
        # sparing the places it visited last time
        great = rng.random() < 0.008
        if great or rng.random() < 0.09:
            wt = (pop + 1) * (1 + trade / (trade.mean() + 1e-9)) * (pop > 0)
            if wt.sum() > 0:
                src = int(rng.choice(n, p=wt / wt.sum()))
                catch = 0.8 if great else 0.42
                hops = 7 if great else 3
                struck, edge = {src}, [src]
                for _ in range(hops):
                    nxt = []
                    for p in edge:
                        for q in w.prov_adj[p]:
                            if q in struck or pop[q] <= 0:
                                continue
                            if rng.random() < catch * (1 - min(S.immunity[q], 12) / 14) / hl[q] ** 2:
                                struck.add(int(q))
                                nxt.append(int(q))
                    edge = nxt
                for p in struck:
                    S.epidemic[p] = max(S.epidemic[p], 1 + rng.uniform(1.5, 3.5) / hl[p] ** 3)
                    S.immunity[p] = 12
                bad = [p for p in struck if S.epidemic[p] >= 2.2]
                if len(bad) >= max(5, n // 12):
                    S.log.note("plague", f"Plague comes to {w.prov_names[src]} and spreads to {len(bad) - 1} "
                               f"other provinces.", provinces=bad, prov=src)
                    S.log.count("pandemic")
    else:
        out = np.flatnonzero(rng.random(n) < risk / hl ** 0.5)
        if rng.random() < 0.004:
            out = np.unique(np.concatenate([out, np.flatnonzero(rng.random(n) < 0.6)]))
            S.log.pandemic(out)
        for p in out:
            S.epidemic[p] = rng.uniform(1.5, 2.6)
            S.immunity[p] = 15
            for q in w.prov_adj[p]:
                if rng.random() < 0.4 and S.immunity[q] == 0:
                    S.epidemic[q] = max(S.epidemic[q], rng.uniform(1.3, 2.0))
                    S.immunity[q] = 12
    if len(out):
        S.log.count("epidemic", len(out))


def fields(S):
    """Map-wide fields used by other systems: smoke from mechanized works, healers' reach."""
    w, pp = S.world, S.pp
    ind = np.zeros(w.W * w.H)
    for f in S.firms:
        if f.alive:
            ind[f.cell] += 0.3 + f.mechanization
    S.smog = box_sum(ind.reshape(w.W, w.H), 2)
    cell = pp.x.astype(np.int64) * w.H + pp.y
    heal = np.bincount(cell[pp.alive & (pp.occ == OCC["healer"])], minlength=w.W * w.H)
    S.healer_field = box_sum(heal.reshape(w.W, w.H), 1) + 0.5 * S.mage_heal
    S.price_last = S.price_year / max(S.TPY, 1)
    S.price_year = np.zeros_like(S.price)
