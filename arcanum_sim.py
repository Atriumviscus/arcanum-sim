"""
Arcanum toy: magick vs technology, as an agent-based model in Mesa.

Run:   python arcanum_sim.py
Needs: pip install mesa matplotlib

Each person has an aptitude from -100 (pure magick) to +100 (pure technology),
like Arcanum's alignment bar. Rules:
  1. Conformity: people drift toward the average aptitude of their neighbors.
  2. Factories: where technologists cluster, a factory gets built.
     Factories pull nearby people toward tech and leave "smog".
  3. Magick fails near tech: mages standing in smog lose power and lean
     toward migrating away from it.
  4. Prodigies: rare random people swing hard toward one extreme.
  5. Ley sites: a few ancient places strengthen magick around them,
     unless smog has reached them.
  6. Feuds: a strong mage and a strong technologist on the same cell may
     drive one of them out of the region (they leave the map).

Things to tweak are all in PARAMS. Change one, run again, see what happens.
"""

import random

import matplotlib.pyplot as plt
import mesa
import numpy as np
from mesa.space import MultiGrid

PARAMS = dict(
    width=40,
    height=40,
    population=600,
    start_tech_bias=0.0,      # shifts everyone's starting aptitude (+ means more tech)
    conformity=0.05,          # how strongly people drift toward neighbors (0-1)
    noise=4.0,                # random personal drift each step
    factory_threshold=40,     # local average aptitude needed to build a factory
    factory_crowd=4,          # people needed nearby to staff a new factory
    factory_pull=0.8,         # aptitude pushed toward tech per step near a factory
    ley_sites=6,              # ancient magick sites that strengthen mages nearby
    ley_pull=0.4,             # aptitude pushed toward magick per step near a ley site
    smog_radius=3,            # how far a factory's smog reaches
    magick_decay=2.0,         # how much a mage weakens per step in smog
    prodigy_chance=0.002,     # chance per step of a big swing
    feud_chance=0.10,         # chance a strong mage/tech pair on one cell feuds
    steps=300,
    seed=7,
)


class Person(mesa.Agent):
    def __init__(self, model, aptitude):
        super().__init__(model)
        self.aptitude = aptitude

    @property
    def is_mage(self):
        return self.aptitude <= -35

    @property
    def is_tech(self):
        return self.aptitude >= 35

    def step(self):
        m = self.model
        p = m.p

        # Move: mages avoid smog, everyone else wanders.
        options = m.grid.get_neighborhood(self.pos, moore=True, include_center=True)
        if self.is_mage:
            options = sorted(options, key=lambda c: m.smog[c] - m.ley_power[c])[:3]
        m.grid.move_agent(self, self.random.choice(options))

        # Conformity toward neighbors.
        neighbors = m.grid.get_neighbors(self.pos, moore=True, include_center=True, radius=1)
        neighbors = [n for n in neighbors if n is not self]
        if neighbors:
            local = sum(n.aptitude for n in neighbors) / len(neighbors)
            self.aptitude += p["conformity"] * (local - self.aptitude)

        # Factories pull toward tech; smog weakens magick.
        if m.smog[self.pos] > 0:
            self.aptitude += p["factory_pull"] * m.smog[self.pos]
            if self.aptitude < 0:
                self.aptitude += p["magick_decay"] * m.smog[self.pos]

        # Ley sites strengthen magick, unless polluted.
        if m.ley_power[self.pos] > 0 and m.smog[self.pos] < 0.5:
            self.aptitude -= p["ley_pull"] * m.ley_power[self.pos]

        # Noise and prodigies.
        self.aptitude += self.random.gauss(0, p["noise"])
        if self.random.random() < p["prodigy_chance"]:
            self.aptitude = self.random.choice([-95, 95])

        self.aptitude = max(-100, min(100, self.aptitude))


class ArcanumModel(mesa.Model):
    def __init__(self, **params):
        super().__init__(seed=params["seed"])
        self.p = params
        self.grid = MultiGrid(params["width"], params["height"], torus=False)
        self.factories = set()
        self.smog = {}
        self.exiled = {"mages": 0, "techs": 0}

        for _ in range(params["population"]):
            apt = self.random.gauss(params["start_tech_bias"], 35)
            person = Person(self, max(-100, min(100, apt)))
            x = self.random.randrange(params["width"])
            y = self.random.randrange(params["height"])
            self.grid.place_agent(person, (x, y))

        self.ley_sites = {(self.random.randrange(params["width"]), self.random.randrange(params["height"]))
                          for _ in range(params["ley_sites"])}
        self.ley_power = {}
        for x in range(params["width"]):
            for y in range(params["height"]):
                d = min(max(abs(lx - x), abs(ly - y)) for lx, ly in self.ley_sites)
                self.ley_power[(x, y)] = max(0.0, 1 - d / 5)

        self._recompute_smog()
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Mages": lambda m: sum(a.is_mage for a in m.agents),
                "Technologists": lambda m: sum(a.is_tech for a in m.agents),
                "Neutral": lambda m: sum(not a.is_mage and not a.is_tech for a in m.agents),
                "Factories": lambda m: len(m.factories),
            }
        )

    def _recompute_smog(self):
        r = self.p["smog_radius"]
        self.smog = {}
        for x in range(self.p["width"]):
            for y in range(self.p["height"]):
                level = 0.0
                for fx, fy in self.factories:
                    d = max(abs(fx - x), abs(fy - y))
                    if d <= r:
                        level += 1 - d / (r + 1)
                self.smog[(x, y)] = min(level, 2.0)

    def _build_factories(self):
        for _, (x, y) in self.grid.coord_iter():
            if (x, y) in self.factories or self.ley_power[(x, y)] > 0.6:
                continue
            if any(max(abs(fx - x), abs(fy - y)) <= 2 for fx, fy in self.factories):
                continue  # factories need some space between them
            people = self.grid.get_neighbors((x, y), moore=True, include_center=True, radius=2)
            if len(people) >= self.p["factory_crowd"]:
                avg = sum(a.aptitude for a in people) / len(people)
                if avg >= self.p["factory_threshold"]:
                    self.factories.add((x, y))

    def _feuds(self):
        for contents, _pos in self.grid.coord_iter():
            mages = [a for a in contents if a.aptitude <= -60]
            techs = [a for a in contents if a.aptitude >= 60]
            if mages and techs and self.random.random() < self.p["feud_chance"]:
                # Whoever's side is weaker locally gets driven out.
                local_balance = sum(a.aptitude for a in contents)
                loser = self.random.choice(mages if local_balance > 0 else techs)
                self.exiled["mages" if loser.is_mage else "techs"] += 1
                self.grid.remove_agent(loser)
                loser.remove()

    def step(self):
        self.datacollector.collect(self)
        self.agents.shuffle_do("step")
        self._feuds()
        if self.steps % 5 == 0:
            self._build_factories()
            self._recompute_smog()


def snapshot(ax, model, title):
    w, h = model.p["width"], model.p["height"]
    smog = np.zeros((h, w))
    for (x, y), v in model.smog.items():
        smog[y, x] = v
    ax.imshow(smog, cmap="Greys", vmin=0, vmax=3, origin="lower", alpha=0.6)
    xs = [a.pos[0] for a in model.agents]
    ys = [a.pos[1] for a in model.agents]
    cs = [a.aptitude for a in model.agents]
    ax.scatter(xs, ys, c=cs, cmap="coolwarm", vmin=-100, vmax=100, s=10)
    if model.factories:
        fx, fy = zip(*model.factories)
        ax.scatter(fx, fy, marker="s", c="black", s=18)
    lx, ly = zip(*model.ley_sites)
    ax.scatter(lx, ly, marker="*", c="gold", edgecolors="purple", s=120)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    random.seed(PARAMS["seed"])
    model = ArcanumModel(**PARAMS)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    snapshot(axes[0], model, "Start (blue = magick, red = tech)")
    shots = {PARAMS["steps"] // 3: axes[1], PARAMS["steps"]: axes[2]}

    for _ in range(PARAMS["steps"]):
        model.step()
        if model.steps in shots:
            snapshot(shots[model.steps], model, f"Step {model.steps}  (■ factory, ★ ley site)")

    df = model.datacollector.get_model_vars_dataframe()
    df[["Mages", "Technologists", "Neutral"]].plot(ax=axes[3])
    axes[3].plot(df.index, df["Factories"], "k--", label="Factories")
    axes[3].legend(fontsize=8)
    axes[3].set_title("Population over time", fontsize=9)

    fig.tight_layout()
    fig.savefig("arcanum_run.png", dpi=110)

    print(df.tail(1).to_string())
    print("Exiled in feuds:", model.exiled)
    print("Saved arcanum_run.png")


if __name__ == "__main__":
    main()
