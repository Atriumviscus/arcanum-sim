"""Everything that happens gets written down here, without interpretation.

- acts:    small events with a place and a time (a crowd, a riot, a volley, a battle, a raid).
           These are what the hindsight classifier clusters into episodes.
- changes: institutional changes (a new ruler, a new government, a border moving, a policy).
- notes:   things worth a line in the chronicle (discoveries, inventions, great lives)."""

from collections import Counter, defaultdict

import numpy as np

ACT_KINDS = ["protest", "riot", "repression", "mutiny", "battle", "raid", "strike", "pogrom", "lynching",
             "massacre", "seizure", "coup", "uprising", "skirmish", "siege", "homicides", "mage_attack"]
AK = {k: i for i, k in enumerate(ACT_KINDS)}


class EventLog:
    def __init__(self, S):
        self.S = S
        self.acts = []          # (tick, x, y, prov, state, kind, n, deaths, org, actor)
        self.changes = []       # dicts
        self.notes = []         # dicts with year, kind, text
        self.counts = defaultdict(Counter)

    # ----------------------------------------------------------------- acts
    def act(self, kind, prov, n=0, deaths=0, x=None, y=None, org=-1, actor=-1, state=None):
        S = self.S
        w = S.world
        if x is None:
            x, y = divmod(int(w.prov_capital[prov]), w.H)
        if state is None:
            state = int(S.prov_owner[prov])
        self.acts.append((S.tick, int(x), int(y), int(prov), int(state), AK[kind], int(n), int(deaths),
                          int(org), int(actor)))

    def acts_array(self):
        dt = np.dtype([("tick", "i4"), ("x", "i2"), ("y", "i2"), ("prov", "i2"), ("state", "i4"),
                       ("kind", "i1"), ("n", "i4"), ("deaths", "i4"), ("org", "i4"), ("actor", "i8")])
        if not self.acts:
            return np.zeros(0, dt)
        return np.array(self.acts, dtype=dt)

    # -------------------------------------------------------------- changes
    def change(self, state, kind, **data):
        S = self.S
        d = dict(tick=S.tick, year=S.year, state=state, kind=kind)
        d.update(data)
        self.changes.append(d)

    # ---------------------------------------------------------------- notes
    def note(self, kind, text, **data):
        S = self.S
        d = dict(year=S.year, tick=S.tick, kind=kind, text=text)
        d.update(data)
        self.notes.append(d)

    def count(self, name, k=1):
        self.counts[self.S.year][name] += k

    # ------------------------------------------------- convenience writers
    def discovery(self, d, kind, finder):
        S = self.S
        w = S.world
        p = int(w.dep_prov[d])
        who = "prospectors" if finder >= 0 else "farmers"
        rich = "a rich " if w.dep_rich[d] else "an " if kind == "iron" else "a "
        self.note("discovery", f"{who.capitalize()} find {rich}{kind} deposit in {w.prov_names[p]}.", prov=p,
                  deposit=int(d), resource=kind)
        self.count(f"{kind} found")

    def rush(self, d):
        S = self.S
        p = int(S.world.dep_prov[d])
        self.note("rush", f"Gold fever: fortune-seekers pour into {S.world.prov_names[p]}.", prov=p)
        self.count("gold rush")

    def drought(self, c, provs):
        S = self.S
        self.note("drought", f"Drought around {S.world.prov_names[c]}; the harvest fails in {len(provs)} provinces.",
                  prov=int(c), provinces=[int(p) for p in provs])
        self.count("drought")

    def pandemic(self, provs):
        self.note("pandemic", f"A great pestilence sweeps {len(provs)} provinces.", provinces=[int(p) for p in provs])
        self.count("pandemic")

    def firm_death(self, f, why):
        self.count("firm closed")
