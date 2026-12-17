"""
Arcanum v2: magick vs industry, with bloodlines, factories and politics.

Run:   python arcanum_v2.py
Needs: pip install mesa matplotlib numpy

One step = one year. Outputs:
  arcanum_v2_run.png        maps + charts
  arcanum_v2_chronicle.txt  the generated history

WHAT'S NEW SINCE v1
  * Magic is innate, rare and inherited. Everyone carries a hidden attunement
    score (bell curve). Only people far out in the tail (about the top 1%)
    are mages, and power rises steeply with the score, like genius.
    Children inherit roughly the average of their parents, pulled back toward
    the mean (regression to the mean). Mages may seek mage partners, so
    bloodlines ("houses") can form.
  * Technology is learned, not innate. Anyone who isn't a mage can adopt it,
    from neighbors, from factory jobs, or from being raised in an industrial
    household.
  * Magic destabilizes technology. Factories near mages break down faster than
    workers can repair them. Ley sites amplify that effect.
  * People are born, age and die. Factories raise how many people the land can
    feed (an industrial population boom); smog raises mortality.
  * Mages are morally varied. Benevolent mages lower the death rate of the
    commoners around them, predatory ones raise it.
  * Two realms. Councils favor industry; mage-ruled realms ban factories.
    A council that keeps losing factories to mages escalates from tolerance to
    zoning to expulsion. Persecuted mages can seize power if they're strong
    enough; an oppressed, industrializing population under mage rule can revolt.

All the knobs are in PARAMS. Change one, run again.
"""

import math
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import mesa
import numpy as np
from mesa.space import MultiGrid

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

PARAMS = dict(
    # World
    width=40,
    height=40,
    start_population=2000,    # to go bigger, grow the map too: keep this near 1.25 x width x height
    years=250,
    start_year=1750,
    seed=12,                  # change for a different history
    ley_sites=5,
    ley_amplify=1.0,          # magic near a ley site is up to (1 + this) times stronger

    # Genetics (magic is innate)
    mage_threshold_z=2.3,     # attunement this many std devs above average = mage (~top 1%)
    heritability=0.6,         # child's attunement = this * parents' average + random
    assortative_mating=0.6,   # chance a mage seeks out another mage as a partner
    power_steepness=1.5,      # power = e^(steepness * (z - threshold)); higher = elite mages dwarf the rest
    prodigy_z=3.4,            # births this far out make the chronicle

    # Demography
    base_capacity=3.0,        # people a pre-industrial cell can feed
    industry_capacity=3.0,    # extra people fed per unit of nearby factory output
    birth_rate=0.12,          # yearly chance an adult 18-45 has a child, when there is room
    famine=0.05,              # extra death rate per unit of overcrowding
    smog_mortality=0.004,     # extra death rate per nearby running factory
    move_rate=0.15,           # yearly chance someone relocates to a nearby cell

    # Technology (learned)
    adopt_base=0.002,         # yearly chance of picking up tech with no exposure
    adopt_neighbors=0.05,     # ...plus this times the share of tech users nearby
    adopt_jobs=0.05,          # ...plus this if factories nearby are hiring
    industrial_upbringing=0.85,  # chance a child of tech parents adopts tech at 14
    found_rate=0.006,         # yearly chance a tech adult tries to found a factory
    workers_needed=6,         # tech adults nearby needed to found and fully staff a factory
    investor_tolerance=0.6,   # investors won't build where magic is stronger than this

    # Magic vs machines
    destabilize=0.06,         # factory condition lost per year per unit of nearby magic
    repair=0.08,              # condition restored per year by a fully staffed factory
    wear=0.01,                # condition lost per year regardless

    # Mage morality
    mage_care=0.15,           # how strongly mage morality changes nearby commoners' death rate
    ruler_care=0.3,           # how strongly a mage ruler's morality affects the whole realm

    # Politics
    escalate_damage=1.5,      # factory damage by mages (10-yr total) that pushes a council to escalate
    escalate_industrial_share=0.2,  # council only escalates once this share of adults use tech
    expel_rate=0.25,          # yearly chance each mage leaves a realm that expels them
    state_per_person=0.02,    # state strength per resident
    state_per_factory=0.3,    # state strength per factory
    coup_rate=0.05,           # yearly coup chance per unit that mage power exceeds state strength
    revolt_threshold=0.25,    # tech share needed under mage rule before revolt is possible
    revolt_rate=0.04,
    brain_drain=0.015,        # yearly chance a tech adult under mage rule emigrates to a council realm
    mage_rule_suppression=0.33,  # tech spreads this fraction as fast under mage rule
                                 # (tipping point: ~0.25 never revolts, ~0.4 nearly always does)
    usurp_ratio=1.5,          # a mage this many times stronger than the archmage takes the throne
)

COUNCIL, MAGE_RULED = "Council", "Mage-ruled"
POLICY_NAMES = ["tolerance", "zoning", "expulsion"]
REALM_NAMES = ["Ashmark", "Ylvaren"]  # west, east

GIVEN_A = ["Ael", "Bran", "Cor", "Dav", "Eli", "Fen", "Gar", "Hal", "Isa", "Jor", "Kel",
           "Lor", "Mir", "Nyl", "Or", "Per", "Quin", "Ras", "Sel", "Tor", "Ul", "Vey", "Wyn", "Zan"]
GIVEN_B = ["a", "en", "is", "or", "ith", "ra", "el", "us", "wen", "ric", "ane", "ion"]
HOUSE_A = ["Ash", "Black", "Cinder", "Dusk", "Ember", "Frost", "Gloam", "Haw", "Iron", "Lark",
           "Mire", "Night", "Oak", "Raven", "Silver", "Thorn", "Vale", "Wyrm", "Grey", "Stone"]
HOUSE_B = ["wood", "crest", "mere", "hollow", "fell", "ward", "vane", "brook", "spire", "holm"]


def article(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


def box_sum(a, r):
    """Sum of each cell's (2r+1) x (2r+1) neighborhood. Fast, any grid size."""
    p = np.pad(a, ((r + 1, r), (r + 1, r)))
    s = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


class Factory:
    def __init__(self, pos, year):
        self.pos = pos
        self.condition = 1.0
        self.output = 0.0
        self.founded = year


class Person(mesa.Agent):
    def __init__(self, model, z, age, surname, tech=False, upbringing=False):
        super().__init__(model)
        p = model.p
        self.z = z                      # hidden attunement (std devs from average)
        self.age = age
        self.surname = surname
        self.is_mage = z >= p["mage_threshold_z"]
        self.tech = tech and not self.is_mage
        self.upbringing = upbringing
        self.given = None
        self.morality = 0.0
        if self.is_mage:
            self.given = self.random.choice(GIVEN_A) + self.random.choice(GIVEN_B)
            self.morality = max(-1.0, min(1.0, self.random.gauss(0, 0.5)))

    # ---- derived traits ----
    @property
    def power(self):
        if not self.is_mage or self.age < 15:
            return 0.0
        p = self.model.p
        return math.exp(p["power_steepness"] * (self.z - p["mage_threshold_z"]))

    @property
    def name(self):
        return f"{self.given} {self.surname}" if self.given else f"a {self.surname}"

    @property
    def temperament(self):
        if self.morality > 0.3:
            return "benevolent"
        if self.morality < -0.3:
            return "predatory"
        return "indifferent"

    # ---- yearly behavior ----
    def step(self):
        m, p = self.model, self.model.p
        self.age += 1

        if self.random.random() < m.mortality(self):
            m.deaths.append(self)
            return

        if self.random.random() < p["move_rate"]:
            self.relocate()

        x, y = self.pos
        if not self.is_mage and not self.tech:
            if self.age == 14 and self.upbringing and self.random.random() < p["industrial_upbringing"]:
                self.tech = True
            elif self.age >= 12 and self.random.random() < m.adopt_prob(x, y):
                self.tech = True

        if self.tech and self.age >= 18 and self.random.random() < p["found_rate"]:
            m.found_requests.append(self.pos)

        if 18 <= self.age <= 45:
            room = 1 - m.pop[x, y] / m.capacity[x, y]
            if room > 0 and self.random.random() < p["birth_rate"] * room:
                mate = self.find_mate()
                if mate is not None:
                    m.births.append((self, mate))

    def relocate(self):
        m = self.model
        options = m.grid.get_neighborhood(self.pos, moore=True, include_center=True)
        options = self.random.sample(options, min(4, len(options))) + [self.pos]
        self.model.grid.move_agent(self, max(options, key=self.score_cell))

    def score_cell(self, c):
        m = self.model
        x, y = c
        noise = self.random.random() * 0.3
        if self.is_mage:
            s = 2.0 * m.ley[x, y] + 0.2 * (m.capacity[x, y] - m.pop[x, y])
            realm = m.realms[m.realm_of(c)]
            if realm["gov"] == COUNCIL and realm["policy"] >= 1:
                s -= 5.0 * m.factory_near[x, y]
            return s + noise
        s = m.capacity[x, y] - m.pop[x, y] - 0.5 * m.smog[x, y]
        if self.tech:
            s += 2.0 * min(1.0, m.jobs[x, y])
        return s + noise

    def find_mate(self):
        m, p = self.model, self.model.p
        if self.is_mage and self.random.random() < p["assortative_mating"]:
            realm = m.realm_of(self.pos)
            pool = [a for a in m.mages if a is not self and 18 <= a.age <= 50
                    and m.realm_of(a.pos) == realm]
            if pool:
                return self.random.choice(pool)
        nearby = m.grid.get_neighbors(self.pos, moore=True, include_center=True, radius=1)
        pool = [a for a in nearby if a is not self and 18 <= a.age <= 50]
        return self.random.choice(pool) if pool else None


class ArcanumModel(mesa.Model):
    def __init__(self, **params):
        try:
            super().__init__(rng=params["seed"])
        except TypeError:  # older Mesa
            super().__init__(seed=params["seed"])
        self.p = p = params
        W, H = p["width"], p["height"]
        self.grid = MultiGrid(W, H, torus=False)
        self.year = p["start_year"]
        self.factories = []
        self.chronicle = []
        self.collapses = 0
        self.exiled = 0
        self.houses = Counter()   # surname -> mages produced

        # Realms: west and east halves.
        self.realms = [
            dict(name=REALM_NAMES[0], gov=COUNCIL, policy=0, ruler=None, damage=[], calm=0),
            dict(name=REALM_NAMES[1], gov=MAGE_RULED, policy=0, ruler=None, damage=[], calm=0),
        ]

        # Ley sites.
        self.ley_sites = [(self.random.randrange(W), self.random.randrange(H))
                          for _ in range(p["ley_sites"])]
        xs, ys = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
        self.ley = np.zeros((W, H))
        for lx, ly in self.ley_sites:
            d = np.maximum(abs(xs - lx), abs(ys - ly))
            self.ley = np.maximum(self.ley, np.clip(1 - d / 5, 0, None))

        # People. A few western workshop towns seed the industrial revolution.
        towns = [(self.random.randrange(W // 2), self.random.randrange(H)) for _ in range(3)]
        for _ in range(p["start_population"]):
            z = self.random.gauss(0, 1)
            surname = self.new_house_name()
            person = Person(self, z, self.random.randrange(0, 60), surname)
            if self.random.random() < 0.04:
                tx, ty = self.random.choice(towns)
                pos = (min(W - 1, max(0, tx + self.random.randint(-2, 2))),
                       min(H - 1, max(0, ty + self.random.randint(-2, 2))))
                person.tech = not person.is_mage and person.age >= 14
            else:
                pos = (self.random.randrange(W), self.random.randrange(H))
            self.grid.place_agent(person, pos)
            if person.is_mage:
                self.houses[surname] += 1

        self.refresh()
        for realm in self.realms:
            if realm["gov"] == MAGE_RULED:
                self.update_ruler(realm, announce=False)
        self.log(f"The age of industry dawns in {REALM_NAMES[0]}. "
                 f"{REALM_NAMES[1]} is ruled by the archmage "
                 f"{self.realms[1]['ruler'].name if self.realms[1]['ruler'] else '(none)'}.")

        self.datacollector = mesa.DataCollector(model_reporters={
            "Population": lambda m: len(m.agents),
            "Tech adults": lambda m: int(m.tech_adult.sum()),
            "Mages": lambda m: len(m.mages),
            "Factories": lambda m: len(m.factories),
            "Collapses (total)": lambda m: m.collapses,
            "Mages west": lambda m: sum(m.realm_of(a.pos) == 0 for a in m.mages),
            "Mages east": lambda m: sum(m.realm_of(a.pos) == 1 for a in m.mages),
            "West ruled by mages": lambda m: int(m.realms[0]["gov"] == MAGE_RULED),
            "East ruled by mages": lambda m: int(m.realms[1]["gov"] == MAGE_RULED),
            "West policy": lambda m: m.realms[0]["policy"],
            "East policy": lambda m: m.realms[1]["policy"],
        })

    # ---------- helpers ----------
    def new_house_name(self):
        return self.random.choice(HOUSE_A) + self.random.choice(HOUSE_B)

    def realm_of(self, pos):
        return 0 if pos[0] < self.p["width"] // 2 else 1

    def log(self, text):
        self.chronicle.append(f"{self.year}: {text}")

    def refresh(self):
        """Rebuild all the map-wide fields from scratch (once per year)."""
        p = self.p
        W, H = p["width"], p["height"]
        self.pop = np.zeros((W, H))
        self.tech_adult = np.zeros((W, H))
        power = np.zeros((W, H))
        care = np.zeros((W, H))
        self.mages = []
        for a in self.agents:
            x, y = a.pos
            self.pop[x, y] += 1
            if a.tech and a.age >= 14:
                self.tech_adult[x, y] += 1
            if a.is_mage:
                self.mages.append(a)
                pw = a.power
                power[x, y] += pw
                care[x, y] += a.morality * pw

        fac_present = np.zeros((W, H))
        output = np.zeros((W, H))
        for f in self.factories:
            fac_present[f.pos] += 1
            output[f.pos] += f.output

        self.magic = box_sum(power, 2) * (1 + p["ley_amplify"] * self.ley)
        self.care = box_sum(care, 1)
        self.factory_near = box_sum(fac_present, 2)
        self.smog = self.factory_near  # factories nearby = smog
        self.jobs = box_sum(output, 3) / max(1, p["workers_needed"]) * 2
        self.capacity = p["base_capacity"] + p["industry_capacity"] * box_sum(output, 3) / 4
        self.tech_near = box_sum(self.tech_adult, 2)
        self.pop_near = box_sum(self.pop, 2)

    def mortality(self, a):
        p = self.p
        x, y = a.pos
        if a.age < 5:
            q = 0.03
        elif a.age < 50:
            q = 0.007
        else:
            q = 0.007 + 0.0035 * (a.age - 50)
        crowd = self.pop[x, y] / self.capacity[x, y] - 1
        if crowd > 0:
            q += p["famine"] * crowd
        q += p["smog_mortality"] * self.smog[x, y]
        if not a.is_mage:
            q *= math.exp(-p["mage_care"] * self.care[x, y])
            realm = self.realms[self.realm_of(a.pos)]
            if realm["gov"] == MAGE_RULED and realm["ruler"] is not None:
                q *= 1 - p["ruler_care"] * realm["ruler"].morality
        return q

    def adopt_prob(self, x, y):
        p = self.p
        share = self.tech_near[x, y] / max(1, self.pop_near[x, y])
        prob = p["adopt_base"] + p["adopt_neighbors"] * share + p["adopt_jobs"] * min(1.0, self.jobs[x, y])
        if self.realms[self.realm_of((x, y))]["gov"] == MAGE_RULED:
            prob *= p["mage_rule_suppression"]
        return prob

    # ---------- yearly phases ----------
    def step(self):
        self.deaths, self.births, self.found_requests = [], [], []
        self.agents.shuffle_do("step")
        self.resolve_deaths()
        self.resolve_births()
        self.refresh()
        self.run_factories()
        self.found_factories()
        self.refresh()
        self.politics()
        self.refresh()
        self.datacollector.collect(self)
        self.year += 1

    def resolve_deaths(self):
        for a in self.deaths:
            if a.is_mage and a.power >= 3:
                self.log(f"The great mage {a.name} ({a.temperament}) dies at {a.age}.")
            self.grid.remove_agent(a)
            a.remove()

    def resolve_births(self):
        p = self.p
        h = p["heritability"]
        noise_sd = math.sqrt(max(0.0, 1 - h * h / 2))
        for mom, dad in self.births:
            z = h * (mom.z + dad.z) / 2 + self.random.gauss(0, noise_sd)
            mage_parents = [x for x in (mom, dad) if x.is_mage]
            surname = (mage_parents[0] if mage_parents else self.random.choice((mom, dad))).surname
            child = Person(self, z, 0, surname, upbringing=mom.tech or dad.tech)
            if child.is_mage and not mage_parents:
                child.surname = self.new_house_name()  # founder of a new house
            self.grid.place_agent(child, mom.pos)
            if child.is_mage:
                self.houses[child.surname] += 1
                if z >= p["prodigy_z"]:
                    where = self.realms[self.realm_of(mom.pos)]["name"]
                    lineage = f"of House {child.surname}" if mage_parents else "to common parents"
                    self.log(f"A prodigy, {child.given}, is born {lineage} in {where}.")

    def run_factories(self):
        p = self.p
        survivors = []
        for f in self.factories:
            x, y = f.pos
            staffing = min(1.0, self.tech_near[x, y] / p["workers_needed"])
            loss = p["destabilize"] * self.magic[x, y]
            f.condition = min(1.0, f.condition + p["repair"] * staffing - loss - p["wear"])
            f.output = f.condition * staffing
            self.realms[self.realm_of(f.pos)]["damage"].append(loss)
            if f.condition <= 0:
                self.collapses += 1
                culprit = max(
                    (a for a in self.mages
                     if max(abs(a.pos[0] - x), abs(a.pos[1] - y)) <= 2 and a.power > 0),
                    key=lambda a: a.power, default=None)
                if culprit is not None and culprit.power >= 1.5:
                    self.log(f"The works at {f.pos} fall silent. Workers blame {culprit.name}.")
            else:
                survivors.append(f)
        self.factories = survivors

    def found_factories(self):
        p = self.p
        taken = [f.pos for f in self.factories]
        for pos in self.found_requests:
            x, y = pos
            if self.realms[self.realm_of(pos)]["gov"] != COUNCIL:
                continue
            if self.tech_near[x, y] < p["workers_needed"]:
                continue
            if self.magic[x, y] > p["investor_tolerance"]:
                continue
            if any(max(abs(x - fx), abs(y - fy)) <= 2 for fx, fy in taken):
                continue
            self.factories.append(Factory(pos, self.year))
            taken.append(pos)

    def update_ruler(self, realm, announce=True):
        idx = self.realms.index(realm)
        candidates = [a for a in self.mages if self.realm_of(a.pos) == idx and a.age >= 18]
        best = max(candidates, key=lambda a: a.power, default=None)
        if best is None:
            realm["gov"], realm["policy"], realm["ruler"] = COUNCIL, 0, None
            self.log(f"No mage remains to rule {realm['name']}. A council of merchants takes power.")
            return
        old = realm["ruler"]
        if best is old:
            return
        old_holds = old is not None and old.pos is not None and self.realm_of(old.pos) == idx
        if old_holds and best.power < self.p["usurp_ratio"] * old.power:
            return
        realm["ruler"] = best
        if not announce:
            return
        if old_holds:
            self.log(f"USURPATION: {best.name} ({best.temperament}) overthrows {old.name} "
                     f"as archmage of {realm['name']}.")
        else:
            self.log(f"{best.name}, {article(best.temperament)} mage, becomes archmage of {realm['name']}.")

    def politics(self):
        p = self.p
        for idx, realm in enumerate(self.realms):
            residents = [a for a in self.agents if self.realm_of(a.pos) == idx]
            adults = [a for a in residents if a.age >= 14]
            mages = [a for a in self.mages if self.realm_of(a.pos) == idx]
            tech_share = sum(a.tech for a in adults) / max(1, len(adults))
            n_fac = sum(self.realm_of(f.pos) == idx for f in self.factories)
            mage_power = sum(a.power for a in mages)
            state = p["state_per_person"] * len(residents) + p["state_per_factory"] * n_fac
            recent = sum(realm["damage"])
            realm["damage"] = []
            realm.setdefault("history", []).append(recent)
            ten_year = sum(realm["history"][-10:])

            if realm["gov"] == COUNCIL:
                # Escalate or relax policy toward mages.
                if ten_year > p["escalate_damage"] and tech_share >= p["escalate_industrial_share"] \
                        and realm["policy"] < 2 and realm["calm"] <= 0:
                    realm["policy"] += 1
                    realm["calm"] = 15
                    self.log(f"{realm['name']}'s council adopts a policy of "
                             f"{POLICY_NAMES[realm['policy']]} toward mages.")
                elif ten_year < p["escalate_damage"] / 4 and realm["policy"] > 0 and realm["calm"] <= -25:
                    realm["policy"] -= 1
                    realm["calm"] = 0
                    self.log(f"{realm['name']} relaxes to a policy of {POLICY_NAMES[realm['policy']]}.")
                realm["calm"] -= 1

                if realm["policy"] >= 1:
                    self.enforce_zoning(idx, mages)
                if realm["policy"] >= 2:
                    self.enforce_expulsion(idx, mages)

                # Persecuted mages may seize power.
                if realm["policy"] >= 1 and state > 0 and mage_power > state:
                    if self.random.random() < p["coup_rate"] * (mage_power / state - 1):
                        realm["gov"], realm["policy"] = MAGE_RULED, 0
                        self.update_ruler(realm, announce=False)
                        self.log(f"COUP: mages led by {realm['ruler'].name} seize {realm['name']}. "
                                 f"Factories are outlawed.")
            else:
                self.update_ruler(realm)
                if realm["gov"] != MAGE_RULED:
                    continue
                ruler = realm["ruler"]
                # An industrializing, badly ruled population may revolt.
                if tech_share > p["revolt_threshold"]:
                    pressure = (tech_share - p["revolt_threshold"]) * (1 - ruler.morality)
                    pressure *= min(1.0, state / max(0.1, mage_power))
                    if self.random.random() < p["revolt_rate"] * pressure * 10:
                        realm["gov"], realm["policy"], realm["ruler"] = COUNCIL, 1, None
                        self.log(f"REVOLUTION: {realm['name']} overthrows {ruler.name}. "
                                 f"A council takes power and begins zoning mages.")
                        continue
                # Skilled workers emigrate to council realms.
                councils = [i for i, r in enumerate(self.realms) if r["gov"] == COUNCIL]
                if councils:
                    for a in adults:
                        if a.tech and self.random.random() < p["brain_drain"]:
                            self.grid.move_agent(a, self.random_cell_in(self.random.choice(councils)))

    def random_cell_in(self, idx, avoid_factories=False):
        W, H = self.p["width"], self.p["height"]
        lo, hi = (0, W // 2) if idx == 0 else (W // 2, W)
        for _ in range(15):
            c = (self.random.randrange(lo, hi), self.random.randrange(H))
            if not avoid_factories or self.factory_near[c] == 0:
                return c
        return c

    def enforce_zoning(self, idx, mages):
        moved = 0
        for a in mages:
            if self.factory_near[a.pos] > 0:
                self.grid.move_agent(a, self.random_cell_in(idx, avoid_factories=True))
                moved += 1
        if moved >= 3:
            self.log(f"{self.realms[idx]['name']} relocates {moved} mages away from its factories.")

    def enforce_expulsion(self, idx, mages):
        other = 1 - idx
        haven = self.realms[other]["gov"] == MAGE_RULED
        left = 0
        for a in mages:
            if self.random.random() < self.p["expel_rate"]:
                left += 1
                if haven:
                    self.grid.move_agent(a, self.random_cell_in(other))
                else:
                    self.exiled += 1
                    self.mages.remove(a)
                    if self.realms[idx]["ruler"] is a:
                        self.realms[idx]["ruler"] = None
                    self.grid.remove_agent(a)
                    a.remove()
        if left:
            if haven:
                dest = f"flee{'s' if left == 1 else ''} to {self.realms[other]['name']}"
            else:
                dest = "is driven into exile" if left == 1 else "are driven into exile"
            self.log(f"{left} mage{'s' if left > 1 else ''} {dest} from {self.realms[idx]['name']}.")


# ---------------- output ----------------

def draw_map(ax, m, title):
    W, H = m.p["width"], m.p["height"]
    bg = np.zeros((H, W, 3))
    for idx, realm in enumerate(m.realms):
        lo, hi = (0, W // 2) if idx == 0 else (W // 2, W)
        bg[:, lo:hi] = (0.93, 0.89, 0.82) if realm["gov"] == COUNCIL else (0.86, 0.86, 0.96)
    shade = np.clip(m.smog.T / 6, 0, 0.5)[..., None]
    ax.imshow(bg * (1 - shade), origin="lower", extent=(-0.5, W - 0.5, -0.5, H - 0.5))
    ax.axvline(W / 2 - 0.5, color="k", lw=0.8, ls=":")

    rng = np.random.default_rng(0)
    commoners = [a for a in m.agents if not a.is_mage]
    pts = np.array([a.pos for a in commoners], dtype=float) + rng.uniform(-0.4, 0.4, (len(commoners), 2))
    colors = ["#d2691e" if a.tech else "#8a8a8a" for a in commoners]
    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], c=colors, s=3, linewidths=0)
    if m.factories:
        fp = np.array([f.pos for f in m.factories])
        ax.scatter(fp[:, 0], fp[:, 1], marker="s", s=22, c=[f.condition for f in m.factories],
                   cmap="Greys", vmin=-0.5, vmax=1, edgecolors="k", linewidths=0.5)
    if m.mages:
        mp = np.array([a.pos for a in m.mages], dtype=float)
        mcol = ["#2e7d32" if a.morality > 0.3 else "#c62828" if a.morality < -0.3 else "#6a1b9a"
                for a in m.mages]
        ax.scatter(mp[:, 0], mp[:, 1], marker="*", s=[20 + 25 * min(a.power, 8) for a in m.mages],
                   c=mcol, edgecolors="white", linewidths=0.4)
    lp = np.array(m.ley_sites)
    ax.scatter(lp[:, 0], lp[:, 1], marker="o", s=90, facecolors="none", edgecolors="gold", linewidths=2)

    for idx, realm in enumerate(m.realms):
        label = realm["name"] + "\n" + realm["gov"]
        if realm["gov"] == COUNCIL:
            label += f" ({POLICY_NAMES[realm['policy']]})"
        ax.text(W / 4 + idx * W / 2, H - 1, label, ha="center", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, lw=0))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    p = PARAMS
    model = ArcanumModel(**p)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    draw_map(axes[0, 0], model, f"{model.year}")
    mid = p["years"] // 2
    for i in range(p["years"]):
        model.step()
        if i + 1 == mid:
            draw_map(axes[0, 1], model, f"{model.year}")
    draw_map(axes[0, 2], model, f"{model.year}")
    fig.suptitle("orange = tech users · grey = commoners · stars = mages (size = power; green benevolent, "
                 "purple indifferent, red predatory) · squares = factories · gold rings = ley sites · "
                 "darker ground = smog", fontsize=9)

    df = model.datacollector.get_model_vars_dataframe()
    df.index = range(p["start_year"] + 1, p["start_year"] + 1 + len(df))

    df[["Population", "Tech adults"]].plot(ax=axes[1, 0])
    axes[1, 0].set_title("People", fontsize=9)

    df[["Factories", "Collapses (total)"]].plot(ax=axes[1, 1])
    axes[1, 1].set_title("Industry", fontsize=9)

    df[["Mages west", "Mages east"]].plot(ax=axes[1, 2], color=["#d2691e", "#3949ab"])
    for col, color, offset in (("West ruled by mages", "#d2691e", 0.0), ("East ruled by mages", "#3949ab", 0.045)):
        ruled = df[col].values
        for yr, flag in zip(df.index, ruled):
            if flag:
                axes[1, 2].axvspan(yr - 0.5, yr + 0.5, ymin=offset, ymax=offset + 0.04, color=color, lw=0)
    axes[1, 2].set_title("Mages by realm  (bars along the bottom = years that realm was mage-ruled)",
                         fontsize=9)
    for ax in axes[1]:
        ax.legend(fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig("arcanum_v2_run.png", dpi=100)

    with open("arcanum_v2_chronicle.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(model.chronicle))

    last = df.iloc[-1]
    print(f"Year {model.year}: population {int(last['Population'])}, "
          f"tech adults {int(last['Tech adults'])}, mages {int(last['Mages'])}, "
          f"factories {int(last['Factories'])}, factories lost {model.collapses}, exiled mages {model.exiled}")
    for realm in model.realms:
        extra = f", policy: {POLICY_NAMES[realm['policy']]}" if realm["gov"] == COUNCIL else \
            f", archmage: {realm['ruler'].name if realm['ruler'] else '-'}"
        print(f"  {realm['name']}: {realm['gov']}{extra}")
    print("Greatest mage houses:", ", ".join(f"{h} ({n})" for h, n in model.houses.most_common(5)))
    print(f"\nChronicle ({len(model.chronicle)} entries), last 15:")
    for line in model.chronicle[-15:]:
        print("  " + line)
    print("\nSaved arcanum_v2_run.png and arcanum_v2_chronicle.txt")


if __name__ == "__main__":
    main()
