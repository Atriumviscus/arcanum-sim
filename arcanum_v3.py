"""
Arcanum v3: a generated continent of rival realms.

Run:   python arcanum_v3.py
Needs: pip install mesa matplotlib numpy opensimplex

One step = one year. Outputs:
  arcanum_v3_run.png        maps + charts
  arcanum_v3_chronicle.txt  the generated history

THE WORLD
  * A continent generated with simplex noise: sea, plains, hills, mountains,
    fertility, iron and coal. Realms are carved out of it (Voronoi regions).
  * Ley sites are academies. Young mages travel there as apprentices; study
    makes them stronger; the strongest master at each academy holds its chair
    and grows stronger with every apprentice under them. Ley also amplifies
    how badly magic disrupts machines nearby.

PEOPLE (two hidden, inherited traits)
  * Attunement. Top ~1% are mages: apprentices (15-29), then masters (30+).
    The next ~1.7% are minor talents who take a trade at 18: healers (lower
    the death rate around them) or battlemages (serve the state).
  * Ingenuity. Becoming a technologist (engineer, inventor, industrialist)
    needs ingenuity AND opportunity: schooling, technologist parents, living
    near industry. Serfdom blocks most of it.
  * Everyone else is a peasant (a serf where serfdom stands) or, where
    factories are hiring, a worker.

GOVERNMENTS (edit GOVERNMENTS below to change how each one behaves)
  * Monarchy: a non-mage royal house. Serfdom at first, factories by royal
    charter, employs court mages. Rising technologists and workers push for
    abolition of serfdom, then for a council.
  * Mage-ruled: the strongest mage rules. Serfdom, no factories. Predatory
    archmages provoke peasant revolts that crown a new (non-mage) king.
  * Council: industrialists' republic. Free labor, schooling, factories.
    Escalates tolerance -> zoning -> expulsion when mages wreck factories.
  * Commune: workers' government. State factories, universal schooling,
    expels mages but keeps useful minor talents.

LABOR MOVEMENT
  Workers' grievance (smog, crowding, exploitation) builds a movement. It
  strikes, wins Factory Acts from councils, gets shot at by kings, and, if it
  grows strong enough, takes power as a Commune.

All the knobs are in PARAMS and GOVERNMENTS. Change one, run again.
To judge a change, compare several seeds, not one run.
"""

import math
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import mesa
import numpy as np
import opensimplex
from matplotlib.colors import ListedColormap
from mesa.space import MultiGrid

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

PARAMS = dict(
    # World
    width=60,
    height=40,
    start_population=2600,    # to go bigger, grow the map too (about 1.1 x land cells)
    years=250,
    start_year=1750,
    seed=5,                   # change for a different continent and history
    realms=5,
    land_fraction=0.62,
    mountain_fraction=0.10,   # share of land that is mountains
    noise_scale=0.075,        # smaller = bigger landmasses
    deposit_fraction=0.06,    # share of land holding iron (same again for coal)

    # Magic (innate)
    mage_threshold_z=2.3,     # top ~1%: true mages
    minor_threshold_z=1.9,    # next ~1.7%: minor talents (healers, battlemages)
    heritability=0.6,
    assortative_mating=0.6,
    power_steepness=1.5,
    prodigy_z=3.4,
    ley_sites=5,
    ley_amplify=1.0,          # magic near a ley site disrupts machines up to (1 + this) times more
    study_to_double=20,       # years of academy study that double a mage's power
    apprentice_bonus=0.15,    # power the chair of an academy gains per apprentice
    battlemage_share=0.4,     # share of minor talents who become battlemages (rest heal)
    court_mage_rate=0.5,      # chance a new master enters royal service under a monarchy
    minor_disruption=0.3,     # minor talents disrupt machines at this fraction of their power

    # Ingenuity (technologists)
    ingenuity_heritability=0.5,
    tech_threshold=2.0,       # ingenuity + opportunity needed; ~2% with no help
    tech_parent_bonus=0.7,
    industry_bonus=0.3,       # growing up near factories

    # Demography
    capacity_per_fertility=6.0,
    industry_capacity=3.0,
    birth_rate=0.12,
    famine=0.05,
    smog_mortality=0.004,
    move_rate=0.15,
    serf_move_rate=0.02,
    worker_welfare=0.9,       # workers' death rate multiplier (wages, goods)
    serf_hardship=1.1,
    healer_care=0.3,
    mage_care=0.15,
    ruler_care=0.3,

    # Industry
    found_rate=0.05,          # yearly chance a technologist tries to found a factory
    commune_found_rate=0.002, # same, per worker, under a commune (state planning)
    jobs_per_factory=10,
    workers_needed=6,
    hire_rate=0.3,
    investor_tolerance=0.6,
    destabilize=0.06,
    repair=0.08,
    wear=0.01,

    # Politics
    escalate_damage=1.5,
    escalate_industrial_share=0.15,
    expel_rate=0.25,
    state_per_person=0.02,
    state_per_factory=0.3,
    state_per_loyal_magic=2.0,  # battlemages and court mages count this much per unit of power
    coup_rate=0.05,
    abolition_rate=0.04,       # monarchy abolishing serfdom once the middle classes grow
    abolition_share=0.10,
    bourgeois_rate=0.03,       # monarchy -> council
    bourgeois_share=0.15,
    modernize_factories=10,    # a monarchy reforms from above once a rival has this many factories
                               # and at least twice its own
    peasant_revolt_rate=0.02,  # under predatory archmages
    liberal_revolt_share=0.08, # technologists + workers needed to topple mage rule
    liberal_revolt_rate=0.03,
    reaction_rate=0.02,        # commune -> council when the movement fades
    brain_drain=0.02,

    # Labor movement
    labor_growth=0.6,
    labor_decay=0.03,
    grievance_floor=0.25,
    strike_rate=0.15,
    reform_rate=0.08,
    repression_rate=0.10,
    uprising_rate=0.25,
    martyr_grievance=0.05,     # permanent grievance added each time troops fire on strikers
    worker_strength=0.15,      # an organized worker's weight against the state in an uprising
)

# How each government behaves. Edit freely.
GOVERNMENTS = {
    "Monarchy":   dict(schooling=0.0,  factories="charter", mage_stance="employ", serfdom=True,
                       exploitation=0.40, color="#c9a227"),
    "Mage-ruled": dict(schooling=-0.5, factories="banned",  mage_stance="rule",   serfdom=True,
                       exploitation=0.50, color="#6a1b9a"),
    "Council":    dict(schooling=0.4,  factories="free",    mage_stance="escalate", serfdom=False,
                       exploitation=0.30, color="#3a6ea5"),
    "Commune":    dict(schooling=0.8,  factories="state",   mage_stance="expel",  serfdom=False,
                       exploitation=0.0, color="#c62828"),
}
GOV_ORDER = list(GOVERNMENTS)
FACTORY_RATE = {"free": 1.0, "charter": 0.5, "banned": 0.0, "state": 0.0}
POLICY_NAMES = ["tolerance", "zoning", "expulsion"]

GIVEN_A = ["Ael", "Bran", "Cor", "Dav", "Eli", "Fen", "Gar", "Hal", "Isa", "Jor", "Kel",
           "Lor", "Mir", "Nyl", "Or", "Per", "Quin", "Ras", "Sel", "Tor", "Ul", "Vey", "Wyn", "Zan"]
GIVEN_B = ["a", "en", "is", "or", "ith", "ra", "el", "us", "wen", "ric", "ane", "ion"]
HOUSE_A = ["Ash", "Black", "Cinder", "Dusk", "Ember", "Frost", "Gloam", "Haw", "Iron", "Lark",
           "Mire", "Night", "Oak", "Raven", "Silver", "Thorn", "Vale", "Wyrm", "Grey", "Stone"]
HOUSE_B = ["wood", "crest", "mere", "hollow", "fell", "ward", "vane", "brook", "spire", "holm"]
PLACE_A = ["Ash", "Bryn", "Cal", "Dorn", "Eld", "Fal", "Gul", "Hel", "Ist", "Kar", "Lys", "Mor",
           "Nor", "Os", "Pel", "Rhun", "Sar", "Tal", "Ulm", "Vor", "Wes", "Yl"]
PLACE_B = ["mark", "varen", "gard", "heim", "oria", "enne", "ost", "wald", "mere", "dun"]


def article(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


def box_sum(a, r):
    """Sum of each cell's (2r+1) x (2r+1) neighborhood."""
    p = np.pad(a, ((r + 1, r), (r + 1, r)))
    s = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


def fbm(xs, ys, octaves=4, offset=0.0):
    total = np.zeros((len(xs), len(ys)))
    amp, freq, norm = 1.0, 1.0, 0.0
    for _ in range(octaves):
        total += amp * opensimplex.noise2array(xs * freq + offset, ys * freq + offset).T
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


class Factory:
    def __init__(self, pos, year):
        self.pos = pos
        self.condition = 1.0
        self.output = 0.0
        self.founded = year


class Person(mesa.Agent):
    def __init__(self, model, z, ingenuity, age, surname, parent_tech=False):
        super().__init__(model)
        p = model.p
        self.z = z
        self.ingenuity = ingenuity
        self.age = age
        self.surname = surname
        self.parent_tech = parent_tech
        self.kind = ("mage" if z >= p["mage_threshold_z"] else
                     "minor" if z >= p["minor_threshold_z"] else "common")
        self.role = "child"
        self.study = 0.0
        self.bonus = 0.0
        self.court = False
        self.given = None
        self.morality = 0.0
        if self.kind == "mage":
            self.given = self.random.choice(GIVEN_A) + self.random.choice(GIVEN_B)
            self.morality = max(-1.0, min(1.0, self.random.gauss(0, 0.5)))
        self.settle_role()

    # ---- traits ----
    @property
    def innate(self):
        p = self.model.p
        return math.exp(p["power_steepness"] * (self.z - p["mage_threshold_z"]))

    @property
    def power(self):
        p = self.model.p
        if self.kind == "mage" and self.age >= 15:
            return self.innate * (1 + min(self.study, p["study_to_double"]) / p["study_to_double"]) + self.bonus
        if self.kind == "minor" and self.age >= 18:
            return self.innate
        return 0.0

    @property
    def disruption(self):
        if self.kind == "minor":
            return self.power * self.model.p["minor_disruption"]
        return self.power

    @property
    def name(self):
        return f"{self.given} {self.surname}" if self.given else f"a {self.surname}"

    @property
    def temperament(self):
        if self.morality > 0.3:
            return "benevolent" if self.kind == "mage" else "just"
        if self.morality < -0.3:
            return "predatory" if self.kind == "mage" else "cruel"
        return "indifferent"

    def settle_role(self):
        """Decide life stage transitions based on age (also used at world start)."""
        p, m = self.model.p, self.model
        if self.kind == "mage":
            if self.age >= 30 and self.role != "master":
                self.role = "master"
                gov = m.gov_at(self.pos) if self.pos is not None else None
                self.court = gov == "Monarchy" and self.random.random() < p["court_mage_rate"]
                if self.pos is None:
                    self.study = self.random.uniform(5, 20)
            elif 15 <= self.age < 30:
                self.role = "apprentice"
        elif self.kind == "minor":
            if self.age >= 18 and self.role == "child":
                self.role = "battlemage" if self.random.random() < p["battlemage_share"] else "healer"
        else:
            if self.age >= 18 and self.role == "child":
                self.role = "technologist" if self.becomes_technologist() else "peasant"

    def becomes_technologist(self):
        m, p = self.model, self.model.p
        if self.pos is None:
            gov = "Monarchy"
            serf, near_industry = True, 0.0
        else:
            realm = m.realm_at(self.pos)
            gov, serf = realm["gov"], realm["serfdom"]
            near_industry = min(1.0, m.jobs[self.pos] / 10)
        score = (self.ingenuity + GOVERNMENTS[gov]["schooling"] - (0.5 if serf else 0)
                 + p["tech_parent_bonus"] * self.parent_tech + p["industry_bonus"] * near_industry)
        return score >= p["tech_threshold"]

    # ---- yearly behavior ----
    def step(self):
        m, p = self.model, self.model.p
        self.age += 1
        if self.random.random() < m.mortality(self):
            m.deaths.append(self)
            return
        self.settle_role()

        serf = self.role == "peasant" and m.realm_at(self.pos)["serfdom"]
        if self.random.random() < (p["serf_move_rate"] if serf else p["move_rate"]):
            self.relocate(serf)
        if self.role == "apprentice" and m.ley[self.pos] > 0.5:
            self.study += 1.0
        elif self.role == "apprentice":
            self.study += 0.3
        elif self.role == "master" and m.ley[self.pos] > 0.5:
            self.study += 0.5

        x, y = self.pos
        if self.role == "peasant":
            rate = m.employment[x, y] * (0.5 if serf else 1.0)
            if rate > 0 and self.random.random() < p["hire_rate"] * rate:
                self.role = "worker"
        elif self.role == "worker":
            if self.random.random() < (1 - m.employment[x, y]) * 0.5:
                self.role = "peasant"

        if self.role == "technologist" and self.random.random() < p["found_rate"]:
            m.found_requests.append(self.pos)
        elif self.role == "worker" and m.realm_at(self.pos)["gov"] == "Commune" \
                and self.random.random() < p["commune_found_rate"]:
            m.found_requests.append(self.pos)

        if 18 <= self.age <= 45:
            room = 1 - m.pop[x, y] / max(0.1, m.capacity[x, y])
            if room > 0 and self.random.random() < p["birth_rate"] * room:
                mate = self.find_mate()
                if mate is not None:
                    m.births.append((self, mate))

    def relocate(self, serf):
        m = self.model
        here = m.realm_map[self.pos]
        options = [c for c in m.grid.get_neighborhood(self.pos, moore=True, include_center=False)
                   if m.land[c] and (not serf or m.realm_map[c] == here)]
        if not options:
            return
        options = self.random.sample(options, min(4, len(options))) + [self.pos]
        m.grid.move_agent(self, max(options, key=self.score_cell))

    def score_cell(self, c):
        m = self.model
        noise = self.random.random() * 0.3
        room = m.capacity[c] - m.pop[c]
        if self.kind == "mage":
            pull = 4.0 if self.role == "apprentice" else 1.5
            s = pull * m.ley[c] + 0.2 * room
            realm = m.realm_at(c)
            hostile = (realm["gov"] == "Council" and realm["policy"] >= 1) or realm["gov"] == "Commune"
            if hostile:
                s -= 5.0 * m.factory_near[c]
            return s + noise
        s = room - 0.5 * m.smog[c]
        if self.role in ("worker", "technologist", "peasant"):
            s += 1.5 * min(1.0, m.jobs[c] / 10)
        return s + noise

    def find_mate(self):
        m, p = self.model, self.model.p
        if self.kind == "mage" and self.random.random() < p["assortative_mating"]:
            idx = m.realm_map[self.pos]
            pool = [a for a in m.mages if a is not self and 18 <= a.age <= 50
                    and m.realm_map[a.pos] == idx]
            if pool:
                return self.random.choice(pool)
        nearby = m.grid.get_neighbors(self.pos, moore=True, include_center=True, radius=1)
        pool = [a for a in nearby if a is not self and 18 <= a.age <= 50]
        return self.random.choice(pool) if pool else None


class ArcanumModel(mesa.Model):
    def __init__(self, **params):
        try:
            super().__init__(rng=params["seed"])
        except TypeError:
            super().__init__(seed=params["seed"])
        self.p = p = params
        self.year = p["start_year"]
        self.factories, self.chronicle = [], []
        self.collapses = self.exiled = self.strikes = 0
        self.houses = Counter()
        self.gov_history = []
        self.build_world()

        W, H = p["width"], p["height"]
        self.grid = MultiGrid(W, H, torus=False)
        self.jobs = np.zeros((W, H))
        weights = self.base_capacity.flatten()
        cells = self.rng.choice(W * H, size=p["start_population"], p=weights / weights.sum())
        for c in cells:
            person = Person(self, self.random.gauss(0, 1), self.random.gauss(0, 1),
                            self.random.randrange(0, 60), self.new_house_name())
            self.grid.place_agent(person, (int(c // H), int(c % H)))
            if person.role == "master" and self.gov_at(person.pos) == "Monarchy":
                person.court = self.random.random() < p["court_mage_rate"]
            if person.kind == "common" and person.age >= 18:
                person.role = "technologist" if person.becomes_technologist() else "peasant"
            if person.kind == "mage":
                self.houses[person.surname] += 1

        self.refresh()
        # Mage rule starts where the mages are: swap governments if needed.
        adult_mages = Counter(int(self.realm_map[a.pos]) for a in self.agents
                              if a.kind == "mage" and a.age >= 18)
        for realm in self.realms:
            idx = self.realms.index(realm)
            if realm["gov"] == "Mage-ruled" and adult_mages[idx] < 2:
                best = max((i for i, r in enumerate(self.realms) if r["gov"] != "Mage-ruled"),
                           key=lambda i: adult_mages[i])
                other = self.realms[best]
                realm["gov"], other["gov"] = other["gov"], "Mage-ruled"
                realm["serfdom"] = GOVERNMENTS[realm["gov"]]["serfdom"]
                other["serfdom"] = True
        for realm in self.realms:
            self.update_ruler(realm, announce=False)
        self.log("The continent at the dawn of industry: " + "; ".join(
            f"{r['name']} ({self.describe_gov(r)})" for r in self.realms) + ".")

        self.datacollector = mesa.DataCollector(model_reporters={
            "Peasants": lambda m: m.count_role("peasant", serf=False),
            "Serfs": lambda m: m.count_role("peasant", serf=True),
            "Workers": lambda m: m.count_role("worker"),
            "Technologists": lambda m: m.count_role("technologist"),
            "Minor talents": lambda m: sum(a.kind == "minor" and a.age >= 18 for a in m.agents),
            "Mages": lambda m: len(m.mages),
            "Factories": lambda m: len(m.factories),
            "Collapses (total)": lambda m: m.collapses,
            "Strikes (total)": lambda m: m.strikes,
        })

    # ---------------- world generation ----------------
    def build_world(self):
        p = self.p
        W, H = p["width"], p["height"]
        opensimplex.seed(p["seed"])
        xs, ys = np.arange(W) * p["noise_scale"], np.arange(H) * p["noise_scale"]
        elev = fbm(xs, ys)
        cx, cy = (W - 1) / 2, (H - 1) / 2
        gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
        edge = np.maximum(abs(gx - cx) / cx, abs(gy - cy) / cy)
        elev = elev - 0.6 * edge ** 3            # sea around the edges
        sea = np.quantile(elev, 1 - p["land_fraction"])
        self.land = elev > sea
        land_elev = elev[self.land]
        mountain = np.quantile(land_elev, 1 - p["mountain_fraction"])
        hill = np.quantile(land_elev, 0.65)
        self.elev = elev
        self.mountains = self.land & (elev >= mountain)
        self.hills = self.land & (elev >= hill) & ~self.mountains

        moist = fbm(xs, ys, offset=100.0)
        moist = (moist - moist.min()) / (moist.max() - moist.min())
        self.fertility = np.where(self.land, 0.35 + 0.65 * moist, 0.0)
        self.fertility[self.hills] *= 0.7
        self.fertility[self.mountains] *= 0.15
        self.base_capacity = p["capacity_per_fertility"] * self.fertility

        def deposits(offset, where):
            n = fbm(xs, ys, octaves=2, offset=offset)
            cut = np.quantile(n[self.land], 1 - p["deposit_fraction"])
            return self.land & (n >= cut) & where
        self.iron = deposits(200.0, self.hills | self.mountains | (elev > np.quantile(land_elev, 0.4)))
        self.coal = deposits(300.0, self.land & ~self.mountains)
        near = lambda a: box_sum(a.astype(float), 4) > 0
        self.resource_access = 0.5 * near(self.iron) + 0.5 * near(self.coal)

        # Realms: nearest seed point, with noisy borders.
        land_cells = list(zip(*np.nonzero(self.land)))
        seeds, min_d = [], math.sqrt(len(land_cells) / p["realms"]) * 0.8
        tries = 0
        while len(seeds) < p["realms"] and tries < 5000:
            c = land_cells[self.random.randrange(len(land_cells))]
            if all(math.dist(c, s) >= min_d for s in seeds):
                seeds.append(c)
            tries += 1
        warp = fbm(xs, ys, octaves=2, offset=400.0) * 6
        dist = np.stack([np.hypot(gx - sx, gy - sy) + warp for sx, sy in seeds])
        self.realm_map = np.where(self.land, dist.argmin(0), -1)

        names = set()
        while len(names) < len(seeds):
            names.add(self.random.choice(PLACE_A) + self.random.choice(PLACE_B))
        govs = ["Council", "Mage-ruled", "Monarchy", "Monarchy"]
        while len(govs) < len(seeds):
            govs.append(self.random.choice(["Monarchy", "Monarchy", "Council", "Mage-ruled"]))
        self.random.shuffle(govs)
        self.realms = []
        for name, gov in zip(sorted(names), govs[:len(seeds)]):
            self.realms.append(dict(name=name, gov=gov, policy=0, serfdom=GOVERNMENTS[gov]["serfdom"],
                                    smog_reg=0.0, labor=0.0, ruler=None, house=None, calm=0,
                                    damage=[], history=[], strike=False, martyrs=0.0))

        # Ley sites (academies) on habitable land, spread apart.
        self.ley_sites, self.academy_names = [], []
        habitable = [c for c in land_cells if not self.mountains[c]]
        tries = 0
        while len(self.ley_sites) < p["ley_sites"] and tries < 5000:
            c = habitable[self.random.randrange(len(habitable))]
            if all(math.dist(c, s) >= 8 for s in self.ley_sites):
                self.ley_sites.append(c)
                self.academy_names.append(self.random.choice(PLACE_A) + self.random.choice(PLACE_B))
            tries += 1
        self.ley = np.zeros((W, H))
        for lx, ly in self.ley_sites:
            d = np.maximum(abs(gx - lx), abs(gy - ly))
            self.ley = np.maximum(self.ley, np.clip(1 - d / 5, 0, None))
        self.chairs = [None] * len(self.ley_sites)

    # ---------------- helpers ----------------
    def new_house_name(self):
        return self.random.choice(HOUSE_A) + self.random.choice(HOUSE_B)

    def realm_at(self, pos):
        return self.realms[self.realm_map[pos]]

    def gov_at(self, pos):
        return self.realm_at(pos)["gov"]

    def describe_gov(self, realm):
        g = realm["gov"]
        if g == "Monarchy":
            return f"Monarchy of House {realm['house']}" if realm["house"] else "Monarchy"
        if g == "Council":
            return f"Council, {POLICY_NAMES[realm['policy']]} toward mages"
        return g

    def count_role(self, role, serf=None):
        n = 0
        for a in self.agents:
            if a.role == role:
                if serf is None or self.realm_at(a.pos)["serfdom"] == serf:
                    n += 1
        return n

    def log(self, text):
        self.chronicle.append(f"{self.year}: {text}")

    def refresh(self):
        p = self.p
        W, H = p["width"], p["height"]
        n = len(self.realms)
        self.pop = np.zeros((W, H))
        workers = np.zeros((W, H))
        labor = np.zeros((W, H))
        techs = np.zeros((W, H))
        disrupt = np.zeros((W, H))
        care = np.zeros((W, H))
        self.mages = []
        self.stats = [dict(residents=0, adults=0, workers=0, techs=0, faction=0.0, loyal=0.0,
                           smog_workers=0.0, crowd=0.0, members=[], tech_list=[]) for _ in range(n)]

        agents = list(self.agents)
        for a in agents:
            if a.kind == "mage":
                self.mages.append(a)
                a.bonus = 0.0
        # Academy chairs gain power from their apprentices.
        for i, (lx, ly) in enumerate(self.ley_sites):
            here = [a for a in self.mages if max(abs(a.pos[0] - lx), abs(a.pos[1] - ly)) <= 2]
            apprentices = sum(a.role == "apprentice" for a in here)
            masters = [a for a in here if a.role == "master"]
            chair = max(masters, key=lambda a: a.innate, default=None)
            if chair is not None:
                chair.bonus = p["apprentice_bonus"] * apprentices
                if chair is not self.chairs[i] and chair.power >= 2:
                    self.log(f"{chair.name} takes the chair of the Academy of {self.academy_names[i]} "
                             f"({apprentices} apprentices).")
            self.chairs[i] = chair

        for a in agents:
            x, y = a.pos
            s = self.stats[self.realm_map[x, y]]
            s["residents"] += 1
            self.pop[x, y] += 1
            if a.age >= 18:
                s["adults"] += 1
            if a.role in ("peasant", "worker"):
                labor[x, y] += 1
            if a.role == "worker":
                workers[x, y] += 1
                s["workers"] += 1
            elif a.role == "technologist":
                techs[x, y] += 1
                s["techs"] += 1
                s["tech_list"].append(a)
            if a.kind != "common":
                disrupt[x, y] += a.disruption
                pw = a.power
                if a.role == "healer":
                    # each healer cuts nearby death rates by about healer_care
                    care[x, y] += p["healer_care"] / p["mage_care"]
                elif a.role == "battlemage" or (a.role == "master" and a.court):
                    s["loyal"] += pw
                elif a.role == "master":
                    s["faction"] += pw
                    care[x, y] += a.morality * pw
                s["members"].append(a)

        fac_present = np.zeros((W, H))
        output = np.zeros((W, H))
        for f in self.factories:
            fac_present[f.pos] += 1
            output[f.pos] += f.output
        reg = np.array([r["smog_reg"] for r in self.realms] + [0.0])[self.realm_map]
        self.factory_near = box_sum(fac_present, 2)
        self.smog = self.factory_near * (1 - reg)
        self.magic = box_sum(disrupt, 2) * (1 + p["ley_amplify"] * self.ley)
        self.care = box_sum(care, 1)
        slots = box_sum(fac_present * p["jobs_per_factory"], 3)
        self.employment = np.clip(slots / np.maximum(1, box_sum(labor, 3)), 0, 1)
        self.jobs = slots
        self.workers_near = box_sum(workers, 3)
        self.slots_near = slots
        self.techs_near = box_sum(techs, 3)
        self.labor_near = box_sum(labor, 2)
        self.capacity = self.base_capacity + p["industry_capacity"] * box_sum(output, 3) / 4

        for a in agents:
            if a.role == "worker":
                s = self.stats[self.realm_map[a.pos]]
                s["smog_workers"] += self.smog[a.pos]
                s["crowd"] += max(0.0, self.pop[a.pos] / max(0.1, self.capacity[a.pos]) - 1)

    def mortality(self, a):
        p = self.p
        x, y = a.pos
        q = 0.03 if a.age < 5 else 0.007 if a.age < 50 else 0.007 + 0.0035 * (a.age - 50)
        crowd = self.pop[x, y] / max(0.1, self.capacity[x, y]) - 1
        if crowd > 0:
            q += p["famine"] * crowd
        q += p["smog_mortality"] * self.smog[x, y]
        if a.kind != "mage":
            q *= math.exp(-p["mage_care"] * self.care[x, y])
            realm = self.realm_at(a.pos)
            if a.role == "worker":
                q *= p["worker_welfare"]
            elif a.role == "peasant" and realm["serfdom"]:
                q *= p["serf_hardship"]
            if realm["ruler"] is not None and realm["gov"] in ("Mage-ruled", "Monarchy"):
                q *= 1 - p["ruler_care"] * realm["ruler"].morality
        return q

    # ---------------- the year ----------------
    def step(self):
        self.deaths, self.births, self.found_requests = [], [], []
        self.agents.shuffle_do("step")
        for a in self.deaths:
            if a.kind == "mage" and a.power >= 3:
                self.log(f"The great mage {a.name} ({a.temperament}) dies at {a.age}.")
            self.grid.remove_agent(a)
            a.remove()
        self.resolve_births()
        self.refresh()
        self.run_factories()
        self.found_factories()
        self.refresh()
        self.politics()
        self.refresh()
        self.datacollector.collect(self)
        self.gov_history.append([GOV_ORDER.index(r["gov"]) for r in self.realms])
        self.year += 1

    def resolve_births(self):
        p = self.p
        h, hi = p["heritability"], p["ingenuity_heritability"]
        sd, sdi = math.sqrt(1 - h * h / 2), math.sqrt(1 - hi * hi / 2)
        for mom, dad in self.births:
            z = h * (mom.z + dad.z) / 2 + self.random.gauss(0, sd)
            ing = hi * (mom.ingenuity + dad.ingenuity) / 2 + self.random.gauss(0, sdi)
            mage_parents = [x for x in (mom, dad) if x.kind == "mage"]
            surname = (mage_parents[0] if mage_parents else self.random.choice((mom, dad))).surname
            tech_parent = "technologist" in (mom.role, dad.role)
            child = Person(self, z, ing, 0, surname, parent_tech=tech_parent)
            if child.kind == "mage" and not mage_parents:
                child.surname = self.new_house_name()
            self.grid.place_agent(child, mom.pos)
            if child.kind == "mage":
                self.houses[child.surname] += 1
                if z >= p["prodigy_z"]:
                    lineage = f"of House {child.surname}" if mage_parents else "to common parents"
                    self.log(f"A prodigy, {child.given}, is born {lineage} in {self.realm_at(mom.pos)['name']}.")

    def run_factories(self):
        p = self.p
        survivors = []
        for f in self.factories:
            realm = self.realm_at(f.pos)
            staffing = min(1.0, self.workers_near[f.pos] / max(1.0, self.slots_near[f.pos]) * 1.5)
            engineers = 1.0 if self.techs_near[f.pos] >= 1 or realm["gov"] == "Commune" else 0.6
            loss = p["destabilize"] * self.magic[f.pos]
            f.condition = min(1.0, f.condition + p["repair"] * staffing - loss - p["wear"])
            f.output = (f.condition * staffing * engineers * (0.6 + 0.4 * self.resource_access[f.pos])
                        * (0.5 if realm["strike"] else 1.0))
            realm["damage"].append(loss)
            if f.condition <= 0:
                self.collapses += 1
                x, y = f.pos
                culprit = max((a for a in self.mages if a.power > 0
                               and max(abs(a.pos[0] - x), abs(a.pos[1] - y)) <= 2),
                              key=lambda a: a.power, default=None)
                if culprit is not None and culprit.power >= 1.5:
                    self.log(f"A works in {realm['name']} falls silent. Workers blame {culprit.name}.")
            else:
                survivors.append(f)
        self.factories = survivors
        for r in self.realms:
            r["strike"] = False

    def found_factories(self):
        p = self.p
        taken = [f.pos for f in self.factories]
        for pos in self.found_requests:
            realm = self.realm_at(pos)
            rate = FACTORY_RATE[GOVERNMENTS[realm["gov"]]["factories"]]
            if realm["gov"] == "Commune":
                rate = 1.0
            if self.random.random() >= rate * (0.2 + 0.8 * self.resource_access[pos]):
                continue
            if self.labor_near[pos] < p["workers_needed"] or self.magic[pos] > p["investor_tolerance"]:
                continue
            if any(max(abs(pos[0] - fx), abs(pos[1] - fy)) <= 2 for fx, fy in taken):
                continue
            self.factories.append(Factory(pos, self.year))
            taken.append(pos)

    # ---------------- politics ----------------
    def update_ruler(self, realm, announce=True):
        idx = self.realms.index(realm)
        members = [a for a in self.agents if self.realm_map[a.pos] == idx]
        if realm["gov"] == "Mage-ruled":
            candidates = [a for a in members if a.kind == "mage" and a.age >= 18]
            best = max(candidates, key=lambda a: a.power, default=None)
            if best is None:
                self.set_gov(realm, "Monarchy", f"No mage remains to rule {realm['name']}.")
                return
            old = realm["ruler"]
            if best is old:
                return
            holds = old is not None and old.pos is not None and self.realm_map[old.pos] == idx
            if holds and best.power < 1.5 * old.power:
                return
            realm["ruler"] = best
            if announce and holds:
                self.log(f"USURPATION: {best.name} ({best.temperament}) overthrows {old.name} "
                         f"as archmage of {realm['name']}.")
            elif announce:
                self.log(f"{best.name}, {article(best.temperament)} mage, becomes archmage of {realm['name']}.")
        elif realm["gov"] == "Monarchy":
            old = realm["ruler"]
            if old is not None and old.pos is not None and self.realm_map[old.pos] == idx:
                return
            heirs = [a for a in members if a.surname == realm["house"] and a.kind != "mage" and a.age >= 16]
            if not heirs:
                adults = [a for a in members if a.kind != "mage" and a.age >= 25]
                if not adults:
                    return
                houses = Counter(a.surname for a in adults)
                new_house = houses.most_common(1)[0][0]
                if realm["house"] and announce:
                    self.log(f"House {realm['house']} of {realm['name']} has no heir. "
                             f"House {new_house} claims the crown.")
                realm["house"] = new_house
                heirs = [a for a in adults if a.surname == new_house]
            prime = [a for a in heirs if a.age <= 55]
            heir = max(prime or heirs, key=lambda a: a.age)
            if heir.given is None:
                heir.given = self.random.choice(GIVEN_A) + self.random.choice(GIVEN_B)
                heir.morality = max(-1.0, min(1.0, self.random.gauss(0, 0.5)))
            realm["ruler"] = heir
            if announce:
                self.log(f"{heir.name}, {article(heir.temperament)} ruler, is crowned in {realm['name']}.")
        else:
            realm["ruler"] = None

    def set_gov(self, realm, gov, reason):
        old = realm["gov"]
        realm["gov"] = gov
        realm["serfdom"] = GOVERNMENTS[gov]["serfdom"]
        realm["policy"] = 2 if gov == "Commune" else (1 if gov == "Council" and old != "Monarchy" else 0)
        realm["ruler"], realm["calm"] = None, 15
        if gov == "Monarchy":
            realm["house"] = None
        if gov in ("Council", "Commune"):
            realm["labor"] *= 0.5
        if gov != "Mage-ruled":
            for a in self.mages:
                if self.realm_map[a.pos] == self.realms.index(realm) and a.court and gov != "Monarchy":
                    a.court = False
        self.log(f"{reason} {realm['name']} becomes: {self.describe_gov(realm)}.")
        self.update_ruler(realm)

    def realm_strength(self, idx):
        p, s = self.p, self.stats[idx]
        n_fac = sum(self.realm_map[f.pos] == idx for f in self.factories)
        return (p["state_per_person"] * s["residents"] + p["state_per_factory"] * n_fac
                + p["state_per_loyal_magic"] * s["loyal"])

    def politics(self):
        p = self.p
        strengths = [self.realm_strength(i) for i in range(len(self.realms))]
        for idx, realm in enumerate(self.realms):
            s = self.stats[idx]
            adults = max(1, s["adults"])
            state = strengths[idx]
            middle = (s["techs"] + s["workers"]) / adults
            gov = realm["gov"]
            realm["calm"] -= 1
            loss = sum(realm["damage"])
            realm["damage"] = []
            realm["history"].append(loss)

            self.labor_movement(realm, s, state)
            if realm["gov"] != gov:
                continue

            if gov == "Monarchy":
                self.update_ruler(realm)
                ruler = realm["ruler"]
                justice = ruler.morality if ruler else 0.0
                facs = [sum(self.realm_map[f.pos] == i for f in self.factories) for i in range(len(self.realms))]
                rival = max((i for i in range(len(self.realms)) if i != idx), key=lambda i: facs[i])
                threatened = facs[rival] >= p["modernize_factories"] and facs[rival] >= 2 * facs[idx]
                if realm["serfdom"] and (middle > p["abolition_share"] or threatened) \
                        and self.random.random() < p["abolition_rate"] * (1 + justice):
                    realm["serfdom"] = False
                    if middle > p["abolition_share"]:
                        self.log(f"{realm['name']} abolishes serfdom.")
                    else:
                        self.log(f"Alarmed by the industrial might of {self.realms[rival]['name']}, "
                                 f"{realm['name']} abolishes serfdom from above.")
                if middle > p["bourgeois_share"] and realm["calm"] <= 0 and \
                        self.random.random() < p["bourgeois_rate"] * (middle - p["bourgeois_share"]) * 10 * (1 - 0.5 * justice):
                    who = ruler.name if ruler else "the crown"
                    self.set_gov(realm, "Council", f"REVOLUTION: the industrial classes depose {who}.")
                    continue
                self.mage_coup(realm, s, state, need=1.5)

            elif gov == "Mage-ruled":
                self.update_ruler(realm)
                if realm["gov"] != "Mage-ruled":
                    continue
                ruler = realm["ruler"]
                commoner_state = p["state_per_person"] * s["residents"]
                ratio = min(1.0, commoner_state / max(0.1, s["faction"] + s["loyal"]))
                if ruler.morality < -0.3 and self.random.random() < p["peasant_revolt_rate"] * -ruler.morality * ratio * 3:
                    self.set_gov(realm, "Monarchy", f"PEASANT REVOLT: the serfs rise against {ruler.name}.")
                    continue
                if middle > p["liberal_revolt_share"] and \
                        self.random.random() < p["liberal_revolt_rate"] * ratio * (1 - ruler.morality):
                    self.set_gov(realm, "Council", f"REVOLUTION: {ruler.name} is overthrown by the townsfolk.")
                    continue
                councils = [i for i, r in enumerate(self.realms) if r["gov"] in ("Council", "Commune")]
                if councils:
                    for a in s["tech_list"]:
                        if self.random.random() < p["brain_drain"]:
                            self.grid.move_agent(a, self.random_cell_in(self.random.choice(councils)))

            elif gov == "Council":
                ten_year = sum(realm["history"][-10:])
                if ten_year > p["escalate_damage"] and middle >= p["escalate_industrial_share"] \
                        and realm["policy"] < 2 and realm["calm"] <= 0:
                    realm["policy"] += 1
                    realm["calm"] = 15
                    self.log(f"{realm['name']}'s council adopts a policy of {POLICY_NAMES[realm['policy']]} toward mages.")
                elif ten_year < p["escalate_damage"] / 4 and realm["policy"] > 0 and realm["calm"] <= -25:
                    realm["policy"] -= 1
                    realm["calm"] = 0
                    self.log(f"{realm['name']} relaxes to a policy of {POLICY_NAMES[realm['policy']]}.")
                if realm["policy"] >= 1:
                    self.enforce_zoning(idx)
                if realm["policy"] >= 2:
                    self.enforce_expulsion(idx)
                if realm["policy"] >= 1:
                    self.mage_coup(realm, s, state, need=1.0)

            elif gov == "Commune":
                self.enforce_zoning(idx)
                self.enforce_expulsion(idx)
                self.mage_coup(realm, s, state, need=1.0)
                if realm["gov"] == "Commune" and realm["labor"] < 0.3 and realm["calm"] <= 0 and \
                        self.random.random() < p["reaction_rate"] * (0.3 - realm["labor"]) * 10:
                    self.set_gov(realm, "Council", "REACTION: the industrialists take back power.")

    def labor_movement(self, realm, s, state):
        p = self.p
        if s["workers"] == 0:
            realm["labor"] = max(0.0, realm["labor"] - p["labor_decay"])
            return
        ws = s["workers"] / max(1, s["adults"])
        grievance = (GOVERNMENTS[realm["gov"]]["exploitation"] + 0.15 * s["smog_workers"] / s["workers"]
                     + 0.5 * s["crowd"] / s["workers"] - 0.3 * realm["smog_reg"] + realm["martyrs"])
        realm["labor"] += p["labor_growth"] * ws * (grievance - p["grievance_floor"]) - p["labor_decay"] * realm["labor"]
        realm["labor"] = min(1.0, max(0.0, realm["labor"]))
        L = realm["labor"]
        if realm["gov"] == "Commune":
            return
        if L > 0.3 and self.random.random() < p["strike_rate"] * L:
            realm["strike"] = True
            self.strikes += 1
            if self.random.random() < 0.3:
                self.log(f"Strikes shut the works of {realm['name']}.")
        ruler = realm["ruler"]
        reformer = realm["gov"] == "Council" or (realm["gov"] == "Monarchy" and ruler is not None
                                                 and ruler.morality > 0.3)
        if L > 0.35 and reformer and realm["smog_reg"] < 0.75 and self.random.random() < p["reform_rate"]:
            realm["smog_reg"] += 0.25
            realm["labor"] -= 0.15
            who = f"{ruler.name} of {realm['name']}" if realm["gov"] == "Monarchy" else realm["name"]
            self.log(f"{who} passes a Factory Act under pressure from the unions.")
        elif L > 0.35 and realm["gov"] == "Monarchy" and self.random.random() < p["repression_rate"]:
            realm["labor"] -= 0.12
            realm["martyrs"] += p["martyr_grievance"]
            who = ruler.name if ruler else "The crown"
            self.log(f"{who}'s troops fire on striking workers in {realm['name']}.")
        if realm["labor"] > 0.55 and realm["calm"] <= 0:
            strength = p["worker_strength"] * s["workers"]
            chance = p["uprising_rate"] * (realm["labor"] - 0.5) / 0.5 * min(1.0, strength / max(0.1, state))
            if self.random.random() < chance:
                self.set_gov(realm, "Commune", "UPRISING: the workers seize power.")

    def mage_coup(self, realm, s, state, need):
        if s["faction"] > need * state and state > 0:
            if self.random.random() < self.p["coup_rate"] * (s["faction"] / (need * state) - 1):
                self.set_gov(realm, "Mage-ruled", "COUP: the mages seize power.")

    def random_cell_in(self, idx, avoid_factories=False):
        cells = np.argwhere(self.realm_map == idx)
        c = tuple(cells[0])
        for _ in range(20):
            c = tuple(int(v) for v in cells[self.random.randrange(len(cells))])
            if not avoid_factories or self.factory_near[c] == 0:
                return c
        return c

    def enforce_zoning(self, idx):
        moved = 0
        for a in self.mages:
            if self.realm_map[a.pos] == idx and self.factory_near[a.pos] > 0:
                self.grid.move_agent(a, self.random_cell_in(idx, avoid_factories=True))
                moved += 1
        if moved >= 3:
            self.log(f"{self.realms[idx]['name']} relocates {moved} mages away from its factories.")

    def enforce_expulsion(self, idx):
        havens = [i for i, r in enumerate(self.realms) if r["gov"] in ("Mage-ruled", "Monarchy") and i != idx]
        left = 0
        for a in list(self.mages):
            if self.realm_map[a.pos] != idx or self.random.random() >= self.p["expel_rate"]:
                continue
            left += 1
            if havens:
                self.grid.move_agent(a, self.random_cell_in(self.random.choice(havens)))
            else:
                self.exiled += 1
                self.mages.remove(a)
                self.grid.remove_agent(a)
                a.remove()
        if left >= 2:
            self.log(f"{left} mages are driven out of {self.realms[idx]['name']}.")


# ---------------- output ----------------

def draw_map(ax, m, title, show_deposits=False):
    W, H = m.p["width"], m.p["height"]
    rgb = np.zeros((W, H, 3))
    rgb[~m.land] = (0.66, 0.80, 0.89)
    low = np.array([0.86, 0.80, 0.62])
    lush = np.array([0.58, 0.74, 0.47])
    f = (m.fertility / max(1e-9, m.fertility.max()))[..., None]
    land_col = low * (1 - f) + lush * f
    rgb[m.land] = land_col[m.land]
    rgb[m.hills] = rgb[m.hills] * 0.85
    rgb[m.mountains] = (0.62, 0.60, 0.58)
    shade = (np.clip(m.smog / 6, 0, 0.5) * m.land)[..., None]
    rgb = rgb * (1 - shade)
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=(-0.5, W - 0.5, -0.5, H - 0.5))

    for i, realm in enumerate(m.realms):
        mask = (m.realm_map == i).astype(float).T
        ax.contour(mask, levels=[0.5], colors=[GOVERNMENTS[realm["gov"]]["color"]], linewidths=1.6,
                   extent=(-0.5, W - 0.5, -0.5, H - 0.5), origin="lower")

    if show_deposits:
        ix, iy = np.nonzero(m.iron)
        ax.scatter(ix, iy, marker="^", s=8, c="#5d4037", alpha=0.6, linewidths=0)
        cx, cy = np.nonzero(m.coal)
        ax.scatter(cx, cy, marker="s", s=6, c="black", alpha=0.45, linewidths=0)

    rng = np.random.default_rng(0)
    colors = {"peasant": "#7f7f7f", "worker": "#e07b00", "technologist": "#1565c0",
              "healer": "#2e7d32", "battlemage": "#b71c1c"}
    people = [a for a in m.agents if a.role in colors]
    if people:
        pts = np.array([a.pos for a in people], float) + rng.uniform(-0.4, 0.4, (len(people), 2))
        ax.scatter(pts[:, 0], pts[:, 1], c=[colors[a.role] for a in people], s=2.5, linewidths=0)
    if m.factories:
        fp = np.array([f.pos for f in m.factories])
        ax.scatter(fp[:, 0], fp[:, 1], marker="s", s=16, c="black", edgecolors="white", linewidths=0.4)
    if m.mages:
        mp = np.array([a.pos for a in m.mages], float)
        mc = ["#2e7d32" if a.morality > 0.3 else "#c62828" if a.morality < -0.3 else "#6a1b9a" for a in m.mages]
        ax.scatter(mp[:, 0], mp[:, 1], marker="*", c=mc, edgecolors="white", linewidths=0.3,
                   s=[12 + 20 * min(a.power, 8) for a in m.mages])
    lp = np.array(m.ley_sites)
    ax.scatter(lp[:, 0], lp[:, 1], marker="o", s=80, facecolors="none", edgecolors="gold", linewidths=1.8)

    for i, realm in enumerate(m.realms):
        cells = np.argwhere(m.realm_map == i)
        cx, cy = cells.mean(0)
        label = realm["name"] + "\n" + realm["gov"]
        if realm["gov"] == "Council":
            label += f" ({POLICY_NAMES[realm['policy']]})"
        if realm["serfdom"]:
            label += "\nserfdom"
        ax.text(cx, cy, label, ha="center", va="center", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75, lw=0))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    p = PARAMS
    model = ArcanumModel(**p)
    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    axes_maps = [fig.add_subplot(gs[0, i]) for i in range(3)]
    draw_map(axes_maps[0], model, f"{model.year}  (▲ iron, ■ coal)", show_deposits=True)
    mid = p["years"] // 2
    for i in range(p["years"]):
        model.step()
        if i + 1 == mid:
            draw_map(axes_maps[1], model, f"{model.year}")
    draw_map(axes_maps[2], model, f"{model.year}")
    fig.suptitle("grey peasants/serfs · orange workers · blue technologists · green healers · dark red battlemages · "
                 "stars = mages (size = power; green benevolent / purple indifferent / red predatory) · "
                 "black squares = factories · gold rings = academies · border color = government", fontsize=9)

    df = model.datacollector.get_model_vars_dataframe()
    years = np.arange(p["start_year"] + 1, p["start_year"] + 1 + len(df))
    df.index = years

    ax = fig.add_subplot(gs[1, 0])
    cols = ["Serfs", "Peasants", "Workers", "Technologists", "Minor talents", "Mages"]
    share = df[cols].div(df[cols].sum(axis=1), axis=0) * 100
    ax.stackplot(years, *[share[c] for c in cols], labels=cols,
                 colors=["#5f5f5f", "#a8a8a8", "#e07b00", "#1565c0", "#81c784", "#6a1b9a"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of adults")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Class structure of the continent", fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    df[["Factories", "Collapses (total)", "Strikes (total)"]].plot(ax=ax)
    ax.set_title("Industry and labor", fontsize=10)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 2])
    hist = np.array(model.gov_history).T
    cmap = ListedColormap([GOVERNMENTS[g]["color"] for g in GOV_ORDER])
    ax.imshow(hist, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(GOV_ORDER) - 0.5, interpolation="nearest",
              extent=(years[0] - 0.5, years[-1] + 0.5, len(model.realms) - 0.5, -0.5))
    ax.set_yticks(range(len(model.realms)))
    ax.set_yticklabels([r["name"] for r in model.realms], fontsize=8)
    ax.set_title("Governments over time", fontsize=10)
    for g in GOV_ORDER:
        ax.plot([], [], color=GOVERNMENTS[g]["color"], lw=6, label=g)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_dir = Path(__file__).resolve().parent   # save next to this script, wherever it's run from
    png = out_dir / "arcanum_v3_run.png"
    chronicle = out_dir / "arcanum_v3_chronicle.txt"
    fig.savefig(png, dpi=100)
    chronicle.write_text("\n".join(model.chronicle), encoding="utf-8")

    last = df.iloc[-1]
    print(f"Year {model.year}: population {len(model.agents)}, technologists {int(last['Technologists'])}, "
          f"workers {int(last['Workers'])}, mages {int(last['Mages'])}, factories {int(last['Factories'])}, "
          f"factories lost {model.collapses}, strikes {model.strikes}, exiled mages {model.exiled}")
    for r in model.realms:
        extra = ""
        if r["ruler"] is not None:
            extra = f", ruled by {r['ruler'].name} ({r['ruler'].temperament})"
        print(f"  {r['name']}: {model.describe_gov(r)}{extra}; labor movement {r['labor']:.2f}"
              f"{'; serfdom' if r['serfdom'] else ''}")
    print("Greatest mage houses:", ", ".join(f"{h} ({n})" for h, n in model.houses.most_common(5)))
    print(f"\nChronicle ({len(model.chronicle)} entries), last 15:")
    for line in model.chronicle[-15:]:
        print("  " + line)
    print(f"\nSaved:\n  {png}\n  {chronicle}")
    if sys.platform == "win32":          # open both with your default apps
        os.startfile(png)
        os.startfile(chronicle)


if __name__ == "__main__":
    main()
