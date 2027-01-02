"""The simulation: holds the world, the people, the organizations, and runs the clock.

    sim = Sim(seed=7)
    sim.run()

Each year has `ticks_per_year` ticks (seasons). Fast things (markets, moods, crowds, battles)
happen every tick; slow things (births, deaths, jobs, inventions, politics) once a year."""

import time

import numpy as np

from . import (analysis, conflict, demography, economy, elites, faith, init, labor, magic, nobility, politics, social,
               tech, unrest)
from .config import ERA_PRESETS, GOVERNMENTS, GOODS, OCC, PARAMS, era_of
from .eventlog import EventLog
from .people import People
from .stats import Stats
from .world import World, box_sum


class Sim:
    def __init__(self, **overrides):
        self.P = P = dict(PARAMS)
        era = era_of(overrides.get("start_year", P["start_year"]))
        P.update(ERA_PRESETS[era])
        P.update(overrides)
        P["era"] = era
        self.rng = np.random.default_rng(P["seed"])
        self.TPY = P["ticks_per_year"]
        self.tick = 0
        self.season = 0
        self.year = P["start_year"]
        self.world = World(P, self.rng)
        self.pp = People()
        self.orgs, self.states, self.firms, self.churches, self.academies, self.bands = [], [], [], [], [], []
        self.houses = []
        self.log = EventLog(self)
        n_prov = self.world.n_prov
        G = len(GOODS)
        self.price = np.tile(np.array([P["base_price"][g] for g in GOODS]), (n_prov, 1))
        self.stock = np.zeros((n_prov, G))
        self.M = np.zeros(n_prov)
        self.dem_ema = np.zeros((n_prov, G))
        self.dem_now = np.zeros((n_prov, G))
        self.supply_tick = np.zeros((n_prov, G))
        self.trade_flow = np.zeros((n_prov, n_prov))
        self.prov_owner = np.full(n_prov, -1, np.int64)
        self.held_by = np.full(n_prov, -1, np.int64)        # band controlling the province, if any
        self.occupier = np.full(n_prov, -1, np.int64)       # enemy state occupying it in a war
        self.control = np.zeros(n_prov)
        self.compliance = np.zeros(n_prov)
        self.corrupt = np.zeros(n_prov)
        self.bandit_risk = np.zeros(n_prov)
        self.export_ban = np.zeros(n_prov, bool)
        self.last_rising = np.full(n_prov, -999)
        self.reign_ends = []
        self.border_cost = np.ones((n_prov, n_prov))
        self.weather = np.ones(n_prov)
        self.irrigation = np.ones(n_prov)
        self.epidemic = np.ones(n_prov)
        self.immunity = np.zeros(n_prov)
        self.rush = np.zeros(n_prov)
        self.violence_rate_prov = np.zeros(n_prov)
        self.bandit_income_prov = np.zeros(n_prov)
        self.loot_by_prov = np.zeros(n_prov)
        self.skim_by_prov = np.zeros(n_prov)
        self.skim_year = np.zeros(n_prov)
        self.harvest_food = np.zeros(n_prov)
        self.famine_deaths = np.zeros(n_prov)
        # culture of honor: self-help violence. 1750 is a world of duels, feuds and vendettas,
        # which fade as states and courts take over the settling of scores
        self.honor = np.full(n_prov, 0.45)
        self.homicides_prov = np.zeros(n_prov)
        self.smog = np.zeros((self.world.W, self.world.H))
        self.healer_field = np.zeros((self.world.W, self.world.H))
        self.magic_field = np.zeros((self.world.W, self.world.H))
        self.tax_by_state = np.zeros(1)
        self.tithe_by_rel = np.zeros(P["religions"])
        self.gold_minted = 0.0
        self.hh = None
        self.unpaid = np.zeros(0, bool)
        self.discharged = 0
        self.migrants_year = 0
        self.births_year = 0
        self.deaths_natural = 0
        self.jobs_changed = 0
        self.wood_rate = 0.5
        self.farm_A = 1.0
        self.house_of = {}
        self.peer, self.peer_alive, self.claims = {}, set(), []
        self.next_ghost = -2               # ids for ancestors who died before the record begins
        self.house_by_hid, self.house_names = {}, {}
        self.price_year = np.zeros_like(self.price)
        self.price_last = self.price.copy()
        self.goods_out_year = 0.0
        self.firm_closures = 0
        self.firm_foundings = 0
        self.food_export_year = np.zeros(n_prov)
        self.inventions = []
        self.unrest_prov = np.zeros(n_prov)
        self.bandit_strength = np.zeros(n_prov)
        self.garrison = np.zeros(n_prov)
        self.pop_prov = np.zeros(n_prov)
        self.emp_tech_now = np.zeros(1, int)
        self.vac_firm = np.zeros(n_prov, int)
        self.vac_tech = np.zeros(n_prov, int)
        self.state_violence = np.zeros((self.world.W, self.world.H))
        self.mage_harm = np.zeros((self.world.W, self.world.H))
        self.mage_heal = np.zeros((self.world.W, self.world.H))
        self.price_ref = self.price[:, 0].copy()
        self.gang_of_prov = {}
        self.occupied_since = {}
        self.battle_deaths = 0
        self.coups = 0
        self.mutinies = 0
        self.wars_declared = 0
        self.exiled = 0
        self.mage_takings = 0.0
        self.multiple_discoveries = []
        self.trade_by_state = np.zeros((1, 1))
        self.export_ema = np.zeros((n_prov, G))
        self.export_pot = np.zeros((n_prov, G))
        self.turn_ema = np.zeros(n_prov)
        self.sales_tick = np.zeros(n_prov)
        self.work_want = np.zeros(n_prov)
        self.work_made = np.zeros(n_prov)
        self.work_fill = np.ones(n_prov)
        self.unsold_year = np.zeros(G)
        self.offered_year = np.zeros(G)
        self.cpi = 1.0
        init.populate(self)
        self.turn_ema = (self.dem_ema * self.price).sum(1)
        tech.setup(self)
        self.refresh_state_arrays()
        self.refresh_kin()
        self.age = (self.tick - self.pp.birth) / self.TPY
        self.dead_this_year = np.zeros(self.pp.n, bool)
        self.stats = Stats(self)
        social.rebuild(self)
        politics.setup(self)
        if P.get("settle_years", 0) > 0:
            self.settle(P["settle_years"])
        self.started = time.time()

    # sums of money written into the rules were chosen for a world where the cost of living stood
    # near 2.4; they move with it (a workshop costs more crowns when a crown buys less)
    @property
    def coin(self):
        return max(float(self.cpi), 0.2) / 2.4

    @property
    def capj(self):
        return self.P["capital_per_job"] * self.coin

    # ------------------------------------------------------------------ before history
    def settle(self, years):
        """Let the economy find its level before the first year: for a few decades markets clear,
        people change trades, firms and lords and treasuries cut their coats to their cloth, and
        nobody ages, rebels or invents. Without this the first decades of every history were the
        model shaking itself into balance (goods at five times their price, merchants ruined)."""
        from . import markets
        pp, P, w = self.pp, self.P, self.world
        n_notes, n_changes, n_acts = len(self.log.notes), len(self.log.changes), len(self.log.acts)
        quick = P["switch_rate"]
        P["switch_rate"] = 0.12                      # people sort themselves out faster than in life
        for y in range(years):
            for s in range(self.TPY):
                self.season = s
                self.refresh_state_arrays()
                politics.tick(self)
                economy.tick(self)
                self.price_year += self.price
            self.mint()
            pp.last_income[:] = pp.income
            pp.income[:] = 0
            labor.yearly(self)
            markets.dealer_payouts(self)
            markets.firms_yearly(self)
            markets.entrepreneurs(self)
            markets.fields(self)
            w.wood += 0.025 * (w.forest_cap - w.wood)
            # nobody starves while the world settles, so nothing stops the villages emptying into
            # the towns: send people back to the land until the harvest feeds everyone with a margin
            need = float((np.where(self.age >= 16, 1.0, 0.6) * pp.alive).sum())
            got = float(self.harvest_food.sum())
            self.harvest_food[:] = 0
            if 0 < got < 1.12 * need:
                far = int((pp.alive & (pp.occ == OCC["farmer"])).sum())
                pool = np.flatnonzero(pp.alive & (self.age >= 16) & (self.age < 60) & (pp.employer < 0) & ~pp.noble
                                      & np.isin(pp.occ, [OCC["idle"], OCC["servant"], OCC["craftsman"]]))
                k = min(len(pool), int(far * ((1.12 * need / got) ** (1 / P["farm_exponent"]) - 1) * 0.5) + 1)
                if k > 0:
                    back = self.rng.choice(pool, k, replace=False)
                    pp.occ[back] = OCC["farmer"]
            elites.yearly(self)
            nobility.houses_update(self)
            economy.churches_yearly(self)
            for si, st in enumerate(self.states):
                st.revenue_last = getattr(st, "revenue_year", 0.0)
                st.revenue_year = 0.0
                politics.set_targets(self, si)
            politics.station(self)
            social.rebuild(self)
            pp.nutr_yr[:] = 0
            pp.health[:] = 1.0
            self.hh = None
            self.trade_flow[:] = 0
            self.migrants_year = self.discharged = 0
        P["switch_rate"] = quick
        # history starts with a clean slate
        del self.log.notes[n_notes:], self.log.changes[n_changes:], self.log.acts[n_acts:]
        self.log.counts.clear()
        for arr in (self.famine_deaths, self.homicides_prov, self.harvest_food, self.food_export_year,
                    self.bandit_income_prov, self.skim_year, self.unsold_year, self.offered_year):
            arr[:] = 0
        self.goods_out_year = 0.0
        self.firm_closures = self.firm_foundings = 0
        self.price_ref = self.price[:, 0].copy()
        pp.expect[:] = pp.living
        pp.griev[:] = 0
        pp.anger[:] = 0
        pp.nutr_yr[:] = 1.0
        for f in self.firms:
            f.founded = self.year
        for st in self.states:
            st.arrears = 0.0
            st.unpaid_years = 0
        self.unpaid = np.zeros(pp.n, bool)
        self.stats = Stats(self)

    # ------------------------------------------------------------------ clock
    def run(self, years=None, progress=True):
        years = years or self.P["years"]
        for i in range(years):
            self.step_year()
            if progress and (i % 25 == 24 or i == years - 1):
                el = time.time() - self.started
                s = self.stats
                print(f"  {self.year}: {self.pp.alive.sum():,} people, {sum(st.alive for st in self.states)} states, "
                      f"{sum(f.alive for f in self.firms)} firms, {len(self.log.acts):,} acts logged ({el:.0f}s)",
                      flush=True)
        return self

    def step_year(self):
        for s in range(self.TPY):
            self.season = s
            self.age = (self.tick - self.pp.birth) / self.TPY
            self.refresh_state_arrays()
            politics.tick(self)
            economy.tick(self)
            nobility.tick(self)
            magic.tick(self)
            unrest.tick(self)
            conflict.tick(self)
            self.stats.tick()
            self.tick += 1
        self.yearly()
        self.year += 1

    def price_level(self):
        """A consumer price index: what a typical basket costs, relative to the starting prices."""
        pp = self.pp
        pop = np.bincount(pp.prov[pp.alive], minlength=self.world.n_prov).astype(float)
        wts = pop / max(pop.sum(), 1)
        base = np.array([self.P["base_price"][g] for g in GOODS])
        rel = (self.price * wts[:, None]).sum(0) / base
        return float(0.55 * rel[0] + 0.15 * rel[1] + 0.30 * rel[3])

    def money_stock(self):
        pp = self.pp
        return float(np.maximum(pp.wealth[pp.alive], 0).sum() + np.maximum(self.M, 0).sum()
                     + sum(max(f.cash, 0) for f in self.firms if f.alive)
                     + sum(max(s.cash, 0) for s in self.states if s.alive)
                     + sum(max(c.cash, 0) for c in self.churches if c.alive))

    def mint(self):
        """When prices sag, treasuries and banks put more coin and credit into circulation (the
        19th-century money supply grew with bank deposits, not only with gold). A soft anchor:
        it keeps wages and fortunes from being measured in an ever-scarcer coin."""
        self.cpi = 0.7 * self.cpi + 0.3 * self.price_level()
        if self.cpi < 0.9:
            new = self.money_stock() * 0.04 * (0.9 - self.cpi) / 0.9 * 4
            alive = [s for s in self.states if s.alive]
            tot = sum(max(getattr(s, "revenue_last", 0.0), 1.0) for s in alive)
            for s in alive:
                s.cash += new * max(getattr(s, "revenue_last", 0.0), 1.0) / tot
            self.minted_year = new
        else:
            self.minted_year = 0.0

    def yearly(self):
        pp = self.pp
        self.mint()
        # close the year's books. What is paid during the year-end reckoning below (merchants'
        # shares of their markets' profits, interest, patrons' gifts) opens next year's account:
        # it used to be wiped before anyone choosing a trade could see it, which is why the
        # merchants all gave up and went farming.
        pp.last_income[:] = pp.income
        pp.income[:] = 0
        self.age = (self.tick - pp.birth) / self.TPY
        demography.yearly(self)
        self.age = (self.tick - pp.birth) / self.TPY
        labor.yearly(self)
        economy_yearly(self)
        tech.yearly(self)
        magic.yearly(self)
        elites.yearly(self)
        economy.churches_yearly(self)
        faith.yearly(self)
        nobility.yearly(self)
        politics.yearly(self)
        conflict.yearly(self)
        unrest.yearly(self)
        self.stats.yearly()
        # end of year: the dead leave the arrays
        pp.compact()
        self.dead_this_year = np.zeros(pp.n, bool)
        self.refresh_kin()
        social.rebuild(self)
        pp.nutr_yr[:] = 0
        self.age = (self.tick - pp.birth) / self.TPY
        self.births_year = self.deaths_natural = self.migrants_year = self.discharged = 0
        self.hh = None

    # ---------------------------------------------------------- bookkeeping
    def refresh_kin(self):
        pp = self.pp
        self.kin_spouse = pp.idx(pp.spouse)
        self.kin_mother = pp.idx(pp.mother)
        self.kin_father = pp.idx(pp.father)
        self.foster_orphans()

    def foster_orphans(self):
        """Children who have lost both parents are taken in by a married couple in their province."""
        pp, rng = self.pp, self.rng
        age = (self.tick - pp.birth) / self.TPY
        orphan = np.flatnonzero(pp.alive & (age < 16) & (self.kin_mother < 0) & (self.kin_father < 0))
        if len(orphan) == 0:
            return
        wives = np.flatnonzero(pp.alive & pp.female & (self.kin_spouse >= 0) & (age >= 20) & (age <= 50))
        if len(wives) == 0:
            return
        for p in np.unique(pp.prov[orphan]):
            o = orphan[pp.prov[orphan] == p]
            ww = wives[pp.prov[wives] == p]
            if len(ww) == 0:
                ww = wives
            m = ww[rng.integers(0, len(ww), len(o))]
            pp.mother[o] = pp.pid[m]
            pp.father[o] = pp.pid[self.kin_spouse[m]]
            self.kin_mother[o] = m
            self.kin_father[o] = self.kin_spouse[m]
            pp.x[o], pp.y[o], pp.prov[o] = pp.x[m], pp.y[m], pp.prov[m]

    def on_people_added(self, k, mother_idx=None, father_idx=None):
        self.kin_spouse = np.concatenate([self.kin_spouse, np.full(k, -1)])
        mo = np.full(k, -1) if mother_idx is None else mother_idx
        fa = np.full(k, -1) if father_idx is None else father_idx
        self.kin_mother = np.concatenate([self.kin_mother, mo])
        self.kin_father = np.concatenate([self.kin_father, fa])
        self.dead_this_year = np.concatenate([self.dead_this_year, np.zeros(k, bool)])
        self.age = (self.tick - self.pp.birth) / self.TPY
        self.unpaid = np.concatenate([self.unpaid, np.zeros(k, bool)]) if len(self.unpaid) else self.unpaid
        if self.hh is not None:
            self.hh = np.concatenate([self.hh, np.arange(self.pp.n - k, self.pp.n)])
        social.extend(self, k)

    def add_org(self, cls, **kw):
        o = cls(id=len(self.orgs), founded=self.year, **kw)
        self.orgs.append(o)
        if hasattr(self, "side_of_org"):          # keep the lookup as long as the list of organizations
            self.side_of_org = np.concatenate([self.side_of_org[:-1], [-1, -1]])
        if o.kind == "state":
            o.gov_start = o.gov
            if hasattr(self, "items"):
                tech.new_state(self, o)
        if o.kind == "band" and o.leader >= 0:
            # who led it, as they were on the day it began: the hindsight classifier asks whether
            # a movement had elite leadership (Aaron's 'vanguard of other elites')
            i = self.pp.one(o.leader)
            if i >= 0:
                o.leader_occ = int(self.pp.occ[i])
                o.leader_notable = bool(self.pp.notable[i])
                o.leader_edu = float(self.pp.edu[i])
                o.leader_mage = bool(self.pp.power[i] > 0.5)
                self.remember(o.leader)
        {"state": self.states, "firm": self.firms, "church": self.churches,
         "academy": self.academies, "band": self.bands, "house": self.houses}[o.kind].append(o)
        return o

    def refresh_state_arrays(self):
        """Per-state numbers as arrays, with a trailing 'nobody' slot so that index -1 works."""
        sts = self.states
        self.NS = len(sts)
        if len(self.tax_by_state) != self.NS:
            self.tax_by_state = np.zeros(self.NS)
        self.tax_rate_arr = np.array([s.tax_rate if s.alive else 0 for s in sts] + [0.0])
        self.serf_arr = np.array([s.serfdom and s.alive for s in sts] + [False])
        lp = {"nobles": 0, "private": 0, "seized": 4, "mages": 1, "church": 2, "collective": 3}
        self.landpol_arr = np.array([lp[GOVERNMENTS[s.gov]["land"]] for s in sts] + [0])
        self.school_arr = np.array([s.schooling if s.alive else 0 for s in sts] + [0.0])
        self.relief_rate = np.array([GOVERNMENTS[s.gov].get("relief", 0.004) if s.alive else 0.0 for s in sts] + [0.0])
        self.magepol_arr = np.array([s.mage_policy for s in sts] + [0])
        self.capital_arr = np.array([s.capital for s in sts] + [0])
        self.state_org_id = np.array([s.id for s in sts] + [-1])
        self.authority_arr = np.array([s.authority if s.alive else 0.0 for s in sts] + [0.0])
        self.lords_arr = np.array([nobility.has_lords(s) for s in sts] + [True])
        # whose side each organization's soldiers fight on: a state's own men, and the retainers of
        # houses that still answer its summons (-1: nobody's; a house in revolt fights for itself)
        side = np.full(len(self.orgs) + 1, -1, np.int64)
        for i, s in enumerate(sts):
            if s.alive:
                side[s.id] = i
        for h in self.houses:
            if h.alive and h.revolt < 0 and 0 <= h.realm < len(sts) and h.loyalty > 0.15 \
                    and nobility.has_lords(sts[h.realm]):
                side[h.id] = h.realm
        self.side_of_org = side
        names = ["farm", "mine", "industry", "transport_land", "transport_water", "health", "info",
                 "military", "firearms", "prospecting", "education", "magic_resistance"]
        self._levers = {k: np.array([s.levers.get(k, 1.0) for s in sts] + [1.0]) for k in names}
        self.occ_wage = np.zeros(len(OCC))
        P = self.P
        c = self.cpi                       # public pay scales follow the price level
        self.occ_wage[OCC["soldier"]] = P["soldier_wage"] * c
        self.occ_wage[OCC["official"]] = P["official_wage"] * c
        self.occ_wage[OCC["clergy"]] = P["clergy_wage"] * c
        self.occ_wage[OCC["scholar"]] = P["scholar_wage"] * c
        self.occ_wage[OCC["healer"]] = P["clergy_wage"] * 1.2 * c
        self.occ_wage[OCC["battlemage"]] = P["soldier_wage"] * 2.0 * c
        self.occ_wage[OCC["technologist"]] = P["scholar_wage"] * 1.2 * c

    def lever_arr(self, name):
        return self._levers[name]

    def academy_power_lever(self):
        """Mages near an academy that has mastered arts of power are stronger."""
        pp, w = self.pp, self.world
        lev = np.ones(pp.n)
        for ac in self.academies:
            pl = getattr(ac, "power_lever", 1.0)
            if pl > 1.0:
                ax, ay = divmod(ac.cell, w.H)
                near = (np.abs(pp.x - ax) <= 3) & (np.abs(pp.y - ay) <= 3)
                lev[near] *= pl
        return lev

    def levers_of_prov(self, prov):
        o = self.prov_owner[prov]
        return {k: float(v[o]) for k, v in self._levers.items()}

    def arr_of_state(self, attr, default=0.0):
        return np.array([getattr(s, attr) if s.alive else default for s in self.states] + [default])

    def firm_wage_arr(self):
        wage = np.zeros(len(self.orgs) + 1)
        is_firm = np.zeros(len(self.orgs) + 1, bool)
        for f in self.firms:
            wage[f.id] = f.wage
            is_firm[f.id] = True
        return wage, is_firm

    def emp_counts_now(self):
        counts, techs = economy.employees_by_org(self)
        self.emp_tech_now = techs
        return counts, techs

    def state_vacancies(self):
        pp = self.pp
        emp = pp.alive & (pp.employer >= 0)
        out = []
        for occ in ("soldier", "official", "scholar"):
            m = emp & (pp.occ == OCC[occ]) & (pp.levy < 0)
            cnt = np.bincount(pp.employer[m], minlength=len(self.orgs) + 1)
            vac = np.array([max(0, int(s.targets.get(occ, 0)) - cnt[s.id]) if s.alive else 0
                            for s in self.states] + [0])
            out.append(vac)
        return out

    def church_vacancies(self):
        pp = self.pp
        m = pp.alive & (pp.employer >= 0) & (pp.occ == OCC["clergy"])
        cnt = np.bincount(pp.employer[m], minlength=len(self.orgs) + 1)
        return np.array([max(0, int(c.targets.get("clergy", 0)) - cnt[c.id]) for c in self.churches])

    def borrow(self, state, amount):
        """A state short of cash borrows from its richest subjects, at a price."""
        if amount <= 0 or not state.alive:
            return 0.0
        # states borrowed to fight (wars, rebellions); in ordinary years a short treasury means
        # wages in arrears, not loans
        emergency = bool(state.wars) or any(b.alive and b.target == self.states.index(state)
                                            and getattr(b, "goal", "") in ("seize", "revolution", "secede")
                                            and b.peak >= 10 for b in self.bands)
        if not emergency:
            return 0.0
        rev = max(getattr(state, "revenue_last", 1.0), 1.0)
        room = 2 * rev - state.debt        # lenders stop lending long before the treasury is hopeless
        if room <= 0:
            return 0.0
        amount = min(amount, room)
        pp = self.pp
        mine = np.flatnonzero(pp.alive & (self.prov_owner[pp.prov] == self.states.index(state)) & (pp.wealth > 20))
        if len(mine) == 0:
            return 0.0
        top = mine[np.argsort(-pp.wealth[mine])[:30]]
        can = pp.wealth[top] * 0.15
        take = min(amount, float(can.sum()))
        if take <= 0:
            return 0.0
        part = can / can.sum() * take
        pp.wealth[top] -= part
        for pid, v in zip(pp.pid[top], part):
            state.bonds[int(pid)] = state.bonds.get(int(pid), 0.0) + float(v)
        state.debt += take
        state.cash += take
        return take

    def place_farmers(self, idx):
        """Put new farmers on fertile land in their province, favoring less crowded cells."""
        if len(idx) == 0:
            return
        pp, w, rng = self.pp, self.world, self.rng
        for p in np.unique(pp.prov[idx]):
            sel = idx[pp.prov[idx] == p]
            cells = w.prov_cells[p]
            wt = w.fertility.ravel()[cells] + 0.02
            c = rng.choice(cells, len(sel), p=wt / wt.sum())
            pp.x[sel], pp.y[sel] = np.divmod(c, w.H)

    def name(self, pid):
        """Given name and house of a person, from their pid (works for the dead too)."""
        from . import names
        rec = getattr(self, "peer", {}).get(pid)
        if rec is not None:              # the register of noble kin: dynastic names, regnal numbers
            num = f" {names.ordinal(rec['regnal'])}" if rec.get("regnal", 1) > 1 else ""
            return f"{rec['g']}{num} {nobility.house_label(self, rec['h'])}"
        i = self.pp.one(pid)
        if i >= 0:
            house, female = int(self.pp.house[i]), bool(self.pp.female[i])
        else:
            house, female = self.house_of.get(pid, (-1, False))
        return f"{names.given_name(self.P['seed'], pid, female)} {nobility.house_label(self, house)}"

    def remember(self, pid):
        """Keep the house of someone notable so their name survives their death."""
        i = self.pp.one(pid)
        if i >= 0:
            self.house_of[pid] = (int(self.pp.house[i]), bool(self.pp.female[i]))


def economy_yearly(S):
    from . import markets
    markets.yearly(S)
