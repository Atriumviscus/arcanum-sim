"""Measurements over time: the numbers the report charts and the scorecard checks."""

from collections import defaultdict

import numpy as np

from .config import GD, GOV_ORDER, OCC


def gini(x):
    x = np.sort(np.maximum(np.asarray(x, float), 0))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


class Stats:
    def __init__(self, S):
        self.S = S
        self.series = defaultdict(list)
        self.state_rows = []           # per state per year
        self.snapshots = {}            # year -> map data
        self.house_status = {}         # decade -> {house: mean status}
        self.price_disp = []
        self.tick_food = []            # (tick, mean food price)
        self.prov_year = []            # per province per year: food price, famine deaths, exports...
        self.frames = defaultdict(list)  # per province per year, for the viewer (small integers)
        self._food_ticks = []
        self._price_ticks = []

    def tick(self):
        S = self.S
        self._food_ticks.append(S.price[:, GD["food"]].copy())
        self._price_ticks.append(S.price.copy())
        S.price_year += S.price

    def yearly(self):
        S = self.S
        pp = S.pp
        a = S.age
        alive = pp.alive
        adult = alive & (a >= 16)
        n_alive = int(alive.sum()) + int(S.dead_this_year.sum())
        sr = self.series
        y = S.year
        sr["year"].append(y)
        sr["population"].append(int(alive.sum()))
        sr["births"].append(S.births_year)
        sr["deaths"].append(int(S.dead_this_year.sum()))
        food = np.array(self._food_ticks)
        self._food_ticks = []
        pop_p = np.bincount(pp.prov[alive], minlength=S.world.n_prov).astype(float)
        wts = pop_p / max(pop_p.sum(), 1)
        mean_food = float((food.mean(0) * wts).sum()) if len(food) else 1.0
        sr["food_price"].append(mean_food)
        # dispersion of grain prices across provinces, weighted by where people live
        lp = np.log(np.maximum(food.mean(0), 1e-6)) if len(food) else np.zeros(len(wts))
        mu = float((lp * wts).sum())
        sr["food_price_dispersion"].append(float(np.sqrt((wts * (lp - mu) ** 2).sum())))
        pr = np.array(self._price_ticks).mean(0) if self._price_ticks else S.price
        self._price_ticks = []
        for g, gi in GD.items():
            if g != "food":
                sr[g + "_price"].append(float((pr[:, gi] * wts).sum()))
        sr["cpi"].append(S.cpi)
        sr["money"].append(S.money_stock())
        sr["minted"].append(getattr(S, "minted_year", 0.0))
        for g, gi in GD.items():
            sr["unsold_" + g].append(float(S.unsold_year[gi] / max(S.offered_year[gi], 1e-9)))
        S.unsold_year[:] = 0
        S.offered_year[:] = 0
        # life expectancy at birth from this year's deaths (a period life table) and infant mortality
        dead = S.dead_this_year
        ages_alive = a[alive | dead]
        ages_dead = a[dead]
        bins = np.array([0, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 200])
        Np = np.histogram(ages_alive, bins)[0].astype(float)
        Dp = np.histogram(ages_dead, bins)[0].astype(float)
        mx = np.where(Np > 0, Dp / np.maximum(Np, 1), 1.0)
        width = np.diff(bins).astype(float)
        width[-1] = 8.0
        qx = np.clip(mx * width / (1 + 0.5 * mx * width), 0, 1)
        qx[-1] = 1.0
        lx = np.concatenate([[1.0], np.cumprod(1 - qx)[:-1]])
        Lx = width * (lx * (1 - qx) + 0.5 * lx * qx)
        Lx[-1] = lx[-1] / max(mx[-1], 1e-3)
        sr["life_expectancy"].append(float(Lx.sum()))
        sr["infant_mortality"].append(float(getattr(S, "infant_deaths", 0) / max(getattr(S, "births_last", S.births_year), 1) * 1000))
        S.births_last = S.births_year
        sr["emigrants"].append(getattr(S, "emigrants_year", 0))
        S.emigrants_year = 0
        sr["farm_share"].append(float((adult & (pp.occ == OCC["farmer"])).sum() / max(adult.sum(), 1)))
        lab = adult & (pp.occ == OCC["laborer"])
        wage = float(pp.last_income[lab].mean()) if lab.any() else 0.0
        sr["laborer_income"].append(wage)
        # deflate by a consumer basket (food, fuel, goods), as Robert Allen's real-wage series do
        basket = (0.55 * mean_food / S.P["base_price"]["food"]
                  + 0.15 * float((S.price[:, GD["fuel"]] * wts).sum()) / S.P["base_price"]["fuel"]
                  + 0.30 * float((S.price[:, GD["goods"]] * wts).sum()) / S.P["base_price"]["goods"])
        sr["real_wage"].append(wage / max(basket, 1e-6))
        sr["real_wage_food"].append(wage / max(mean_food, 1e-6))
        far = adult & (pp.occ == OCC["farmer"])
        sr["farmer_income"].append(float(pp.last_income[far].mean()) if far.any() else 0.0)
        sr["gini_wealth"].append(gini(pp.wealth[adult]))
        sr["gini_income"].append(gini(pp.last_income[adult]))
        w_sorted = np.sort(pp.wealth[adult])[::-1]
        top = w_sorted[: max(1, len(w_sorted) // 100)].sum()
        sr["top1_share"].append(float(top / max(w_sorted.sum(), 1e-9)))
        sr["nutrition"].append(float(pp.nutr_yr[alive].mean()))
        sr["living"].append(float(pp.living[adult].mean()))
        sr["trust"].append(float(pp.trust[adult].mean()))
        sr["grievance"].append(float(pp.griev[adult].mean()))
        sr["literacy"].append(float((pp.edu[adult] >= 3).mean()))
        owner_ad = S.prov_owner[pp.prov[adult]]
        lit_s = np.bincount(owner_ad[owner_ad >= 0], (pp.edu[adult] >= 3)[owner_ad >= 0], minlength=len(S.states))
        cnt_s = np.bincount(owner_ad[owner_ad >= 0], minlength=len(S.states))
        S.literacy_by_state = lit_s / np.maximum(cnt_s, 1)
        sr["iq"].append(float(pp.iq[adult & (a < 40)].mean()))
        sr["homicides"].append(float(S.homicides_prov.sum()))
        sr["homicide_rate"].append(float(S.homicides_prov.sum() / max(n_alive, 1) * 1e5))
        sr["famine_deaths"].append(float(S.famine_deaths.sum()))
        sr["firms"].append(sum(f.alive for f in S.firms))
        sr["firm_workers"].append(int((adult & (pp.occ == OCC["laborer"])).sum()))
        sr["firm_closures"].append(S.firm_closures)
        sr["firm_foundings"].append(S.firm_foundings)
        sr["mechanization"].append(float(np.mean([f.mechanization for f in S.firms if f.alive] or [0])))
        sr["goods_output"].append(float(S.goods_out_year))
        sr["food_output"].append(float(S.harvest_food.sum()))
        sr["output_per_capita"].append(float((S.goods_out_year * 1.2 + S.harvest_food.sum()) / max(alive.sum(), 1)))
        for o in ["farmer", "laborer", "craftsman", "merchant", "soldier", "official", "clergy", "technologist",
                  "owner", "landlord", "bandit", "idle", "mage", "apprentice", "healer", "battlemage", "scholar",
                  "servant"]:
            sr["n_" + o].append(int((alive & (pp.occ == OCC[o])).sum()))
        sr["states"].append(sum(s.alive for s in S.states))
        for g in GOV_ORDER:
            sr["gov_" + g].append(sum(1 for s in S.states if s.alive and s.gov == g))
        sr["inventions"].append(len(getattr(S, "inventions", [])))
        sr["mean_control"].append(float((S.control * wts).sum()))
        sr["urban_share"].append(float((adult & (pp.occ != OCC["farmer"])).mean()))
        sr["migrants"].append(S.migrants_year)
        lev = S.lever_arr("industry")[:-1]
        sr["industry_lever"].append(float(lev.max()) if len(lev) else 1.0)
        sr["mean_edu"].append(float(pp.edu[adult].mean()))
        tf = (S.births_year / max(int((alive & pp.female & (a >= 16) & (a <= 45)).sum()), 1)) * 30
        sr["tfr"].append(tf)
        sr["mean_age_death"].append(float(a[S.dead_this_year].mean()) if S.dead_this_year.any() else 0.0)
        # per state
        for si, st in enumerate(S.states):
            if not st.alive:
                continue
            mine = alive & (S.prov_owner[pp.prov] == si)
            self.state_rows.append(dict(
                year=y, state=si, name=st.name, gov=st.gov, pop=int(mine.sum()),
                provinces=int((S.prov_owner == si).sum()), revenue=getattr(st, "revenue_last", 0.0),
                debt=st.debt, cash=st.cash, legitimacy=st.legitimacy, tax=st.tax_rate,
                soldiers=int((mine & (pp.occ == OCC["soldier"])).sum()),
                control=float(S.control[S.prov_owner == si].mean()) if (S.prov_owner == si).any() else 0,
                ruler=st.leader, firms=sum(1 for f in S.firms if f.alive and S.prov_owner[f.prov] == si),
                industry=st.levers.get("industry", 1.0), capital=int(st.capital), wars=sorted(int(e) for e in st.wars),
                mage_policy=int(st.mage_policy), serfdom=bool(st.serfdom), persecutes=int(st.persecutes),
                authority=float(st.authority), law=str(st.law), house=int(st.house), regent=int(st.regent >= 0),
                lords=bool(st.gov in ("Monarchy", "Theocracy", "Mage-ruled", "Junta", "Warlord"))))
        # the crown, the lords and the church
        kind = np.array([o.kind for o in S.orgs] + ["x"])
        sol = alive & (pp.occ == OCC["soldier"]) & (pp.employer >= 0)
        ek = kind[pp.employer[sol]]
        lv = pp.levy[sol] >= 0
        sr["n_noble"].append(int((alive & pp.noble).sum()))
        sr["n_lords"].append(int((alive & (pp.rank >= 2)).sum()))
        sr["n_houses"].append(sum(1 for h in S.houses if h.alive))
        sr["n_retainers"].append(int(((ek == "house") & ~lv).sum()))
        sr["n_crown_soldiers"].append(int(((ek == "state") & ~lv).sum()))
        sr["n_levied"].append(int(lv.sum()))
        live = [(s, float(pop_p[S.prov_owner == i].sum())) for i, s in enumerate(S.states) if s.alive]
        lw = [(s, n_) for s, n_ in live if s.gov in ("Monarchy", "Theocracy", "Mage-ruled", "Junta", "Warlord")]
        tot = sum(n_ for _, n_ in lw)
        sr["authority"].append(sum(s.authority * n_ for s, n_ in lw) / tot if tot > 0 else float("nan"))
        sr["lords_share"].append(tot / max(sum(n_ for _, n_ in live), 1))
        sr["claims"].append(len(S.claims))
        sr["serf_share"].append(sum(n_ for s, n_ in live if s.serfdom) / max(sum(n_ for _, n_ in live), 1))
        mk, ms, mp = S.manor_kind, S.manor_share, S.manor_prov
        land = ms * pop_p[mp]
        tl = max(float(land.sum()), 1.0)
        for nm, k in (("land_noble", 0), ("land_church", 1), ("land_crown", 2), ("land_free", 3)):
            sr[nm].append(float(land[mk == k].sum()) / tl)
        self.frame(food, pop_p, adult)
        # province-year table for famine-with-exports and price convergence checks
        exports = S.food_export_year
        for p in range(S.world.n_prov):
            self.prov_year.append((y, p, float(food.mean(0)[p]) if len(food) else 1.0, float(S.famine_deaths[p]),
                                   float(exports[p]), int(pop_p[p])))
        # house status for status persistence across generations
        if y % 10 == 0:
            from .demography import OCC_STATUS
            st_ = OCC_STATUS[pp.occ] + 0.15 * pp.edu + 0.3 * np.log1p(np.maximum(pp.wealth, 0))
            h = pp.house[adult]
            cnt = np.bincount(h)
            tot = np.bincount(h, st_[adult])
            keep = np.flatnonzero(cnt >= 3)
            self.house_status[y] = dict(zip(keep.tolist(), (tot[keep] / cnt[keep]).tolist()))
        if (y - S.P["start_year"]) % S.P["snapshot_years"] == 0 or y == S.P["start_year"] + S.P["years"] - 1:
            self.snapshot()
        # reset yearly counters
        S.homicides_prov[:] = 0
        S.famine_deaths[:] = 0
        S.harvest_food[:] = 0
        S.goods_out_year = 0.0
        S.firm_closures = S.firm_foundings = 0
        S.food_export_year[:] = 0
        S.bandit_income_prov[:] = 0
        S.skim_year[:] = 0

    def frame(self, food, pop_p, adult):
        """One year of the map for the viewer: a few numbers per province, kept as small integers."""
        S = self.S
        pp, w = S.pp, S.world
        n = w.n_prov
        alive = pp.alive
        fr = self.frames
        i16 = lambda v: np.round(v).astype(np.int32)
        fr["owner"].append(S.prov_owner.astype(np.int32).copy())
        fr["pop"].append(pop_p.astype(np.int32))
        fp = food.mean(0) if len(food) else S.price[:, GD["food"]]
        fr["food"].append(i16(fp * 100))                                  # bread price, hundredths
        fr["ctl"].append(i16(np.clip(S.control, 0, 1) * 100))            # the state's reach, %
        fr["unrest"].append(i16(np.clip(S.unrest_prov, 0, 9.99) * 100))
        fr["famine"].append(i16(S.famine_deaths))
        fr["hom"].append(i16(S.homicides_prov))
        firms = np.zeros(n, np.int32)
        mech = np.zeros(n)
        for f in S.firms:
            if f.alive:
                firms[f.prov] += 1
                mech[f.prov] = max(mech[f.prov], f.mechanization)
        fr["firms"].append(firms)
        fr["mech"].append(i16(mech * 100))
        nad = np.bincount(pp.prov[adult], minlength=n)
        share = lambda m: i16(100 * np.bincount(pp.prov[m], minlength=n) / np.maximum(nad, 1))
        is_firm = np.zeros(len(S.orgs) + 1, bool)
        for f in S.firms:
            if f.alive:
                is_firm[f.id] = True
        fr["ind"].append(share(adult & (pp.employer >= 0) & is_firm[np.clip(pp.employer, 0, len(S.orgs))]))  # % working for firms
        fr["farm"].append(share(adult & (pp.occ == OCC["farmer"])))
        fr["lit"].append(share(adult & (pp.edu >= 3)))
        mg = alive & np.isin(pp.occ, [OCC["mage"], OCC["battlemage"], OCC["healer"]])
        fr["mages"].append(np.bincount(pp.prov[mg], minlength=n).astype(np.int32))
        rc = np.zeros((n, len(S.religion_names)))
        np.add.at(rc, (pp.prov[alive], pp.religion[alive].astype(int)), 1)
        fr["rel"].append(np.where(rc.sum(1) > 0, rc.argmax(1), -1).astype(np.int32))
        fr["liv"].append(i16(100 * np.bincount(pp.prov[adult], pp.living[adult], minlength=n) / np.maximum(nad, 1)))
        fr["held"].append(S.held_by.astype(np.int32).copy())
        fr["lord"].append(S.title_house.astype(np.int32).copy())         # which house holds each county (-1: the crown)
        fr["occ"].append(S.occupier.astype(np.int32).copy())
        fr["bandits"].append(i16(np.clip(S.bandit_strength, 0, 999)))
        pm = w.prov_map.ravel()
        land = pm >= 0
        smog = np.bincount(pm[land], S.smog.ravel()[land], minlength=n) / np.maximum(w.prov_area, 1)
        fr["smog"].append(i16(smog * 10))
        # the year's biggest trade flows between provinces: [from, to, value]
        tf = getattr(S, "trade_year", None)
        if tf is not None and tf.any():
            top = np.argsort(tf.ravel())[::-1][:40]
            top = top[tf.ravel()[top] > 0]
            fr["trade"].append([[int(k // n), int(k % n), int(round(tf.ravel()[k]))] for k in top])
        else:
            fr["trade"].append([])

    def snapshot(self):
        S = self.S
        pp, w = S.pp, S.world
        alive = pp.alive
        cell = pp.x.astype(np.int64) * w.H + pp.y
        pop = np.bincount(cell[alive], minlength=w.W * w.H)
        self.snapshots[S.year] = dict(
            owner=S.prov_owner.copy(), pop=pop.reshape(w.W, w.H),
            firms=[(f.cell, f.sector, f.mechanization) for f in S.firms if f.alive],
            mages=[(int(pp.x[i]), int(pp.y[i]), float(pp.power[i]), float(pp.H[i]))
                   for i in np.flatnonzero(alive & (pp.occ == pp.occ.dtype.type(OCC["mage"])))],
            states=[(s.name, s.gov, s.color, s.alive) for s in S.states],
            held=S.held_by.copy(), smog=S.smog.copy(), wood=w.wood.copy())
