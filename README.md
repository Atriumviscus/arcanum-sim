# Arcanum Sim

**A procedural history generator: magic vs. the Industrial Revolution.**

An agent-based simulation of a fantasy continent from 1750 to 2000. Thousands of individual people are born, inherit traits, take up trades, have children and die. Mages hoard power in their academies, engineers build factories, workers organize, and governments rise and fall. None of the history is scripted. Every run writes its own chronicle of coups, revolutions, dynasties and strikes.

It's inspired by *Arcanum: Of Steamworks and Magick Obscura*, *Dwarf Fortress* (especially its world generation and legends), *Crusader Kings* and *Victoria*. The real interest is in **systems**: simple rules that interact to produce surprising, believable history.

![A 250-year run: maps at 1750, 1875 and 2000, class structure, industry and governments over time](docs/screenshot.png)

---

## Quick start

Requires Python 3.12+ (the current Mesa release needs it).

```bash
pip install mesa matplotlib numpy opensimplex
python arcanum_v3.py
```

A run takes about 5–10 seconds. It saves two files **next to the script** and opens them on Windows:

- `arcanum_v3_run.png`: maps at the start, middle and end, plus charts
- `arcanum_v3_chronicle.txt`: the generated history, year by year

Every setting is in the `PARAMS` dict at the top of the file. Change `seed` for a different continent and a different history.

---

## A taste of the output

From one run (seed 5):

```
1804: Alarmed by the industrial might of Talvaren, Helost abolishes serfdom from above.
1850: UPRISING: the workers seize power. Talvaren becomes: Commune.
1876: REACTION: the industrialists take back power. Talvaren becomes: Council, zoning toward mages.
1891: UPRISING: the workers seize power. Talvaren becomes: Commune.
1907: REACTION: the industrialists take back power. Talvaren becomes: Council, zoning toward mages.
1937: UPRISING: the workers seize power. Helmark becomes: Commune.
1942: COUP: the mages seize power. Helost becomes: Mage-ruled.
1942: Veywen Ironholm, a predatory mage, becomes archmage of Helost.
1979: REACTION: the industrialists take back power. Helmark becomes: Council, zoning toward mages.
```

Change the seed and you get a different continent with a different story.

---

## The world's rules

### The core idea
Magic and technology are opposites in a specific way:

- **Magic is innate, rare and doesn't scale.** You're born with it or you aren't. It acts like an aristocracy of blood.
- **Technology is learned, scalable and accumulates.** Anyone with talent and opportunity can build on it. It acts like a rising middle class.
- **Magic destabilizes technology.** Machines break down near powerful mages. To industry, mages are a literal externality, which gives governments a reason to zone, expel or co-opt them.

Most of the interesting behavior comes from that asymmetry.

### People
Each person carries two hidden, inherited traits:

| Trait | Who has it | What it does |
|---|---|---|
| **Attunement** | Top ~1%: mages. Next ~1.7%: minor talents. | Mages train as apprentices (15–29), then become masters. Minor talents become **healers** (lower nearby death rates) or **battlemages** (serve the state). |
| **Ingenuity** | Everyone, on a bell curve | A person becomes a **technologist** (engineer, inventor, industrialist) only if ingenuity *plus opportunity* clears a bar. Opportunity is schooling, technologist parents and growing up near industry. Serfdom blocks most of it. |

Everyone else is a peasant, a serf (where serfdom exists) or a factory worker (where factories are hiring). Inheritance uses regression to the mean, so mage bloodlines fade unless mages marry each other. Closed mage castes emerge on their own.

### Academies
Ley sites are academies. Young mages travel there as apprentices; years of study make them stronger; and the **chair** of each academy gains power from every apprentice under them. (Think of the worst kind of tenured professor.)

### Governments
Each government type is a row in a data table (`GOVERNMENTS`). It sets schooling, who may build factories, the stance toward mages, serfdom and how hard workers are exploited.

| Government | In short |
|---|---|
| **Monarchy** | Non-mage royal house with heirs and dynasties. Serfdom at first, factories by royal charter, employs court mages. |
| **Mage-ruled** | The strongest mage rules until death or usurpation. Serfdom, no factories. |
| **Council** | Industrialists' republic. Free labor, schooling, factories. Escalates from tolerance to zoning to expulsion when mages wreck its factories. |
| **Commune** | Workers' government. State factories, universal schooling. Expels mages but keeps the useful minor talents. |

Ways governments change:

- **Reform from above:** a serf monarchy abolishes serfdom once a rival clearly out-industrializes it (think Prussia after 1806, Russia after the Crimean War).
- **Peasant revolts** against predatory archmages crown a new, non-mage house.
- **Liberal revolutions:** a growing industrial class deposes a king.
- **Mage coups** when a persecuted mage faction outweighs the state.
- **Labor movement:** grievance from smog, crowding and exploitation builds a movement that strikes and wins reforms. Just rulers pass Factory Acts; others send troops. Each massacre adds permanent grievance, and a strong enough movement takes power as a Commune.
- **Reaction:** industrialists retake a commune once the movement fades.

### The land
The continent is generated with simplex noise: sea, plains, hills, mountains, fertility, iron and coal. Realms are noisy Voronoi regions. Fertility sets how many people the land can feed, factories raise that ceiling, and smog lowers life expectancy.

---

## How the code works

Built on **[Mesa](https://mesa.readthedocs.io/)**, Python's agent-based modeling framework.

- `Person(mesa.Agent)`: one human, holding traits, age, role, house (surname) and morality (for mages and rulers).
- `ArcanumModel(mesa.Model)`: the world, holding the map, realms, factories and chronicle.
- **One step = one year**, in phases:
  1. Every person acts in random order: ages, may die, moves, studies, gets hired or laid off, may found a factory, may have a child.
  2. Deaths and births are **queued and applied afterwards**, so the agent set never changes while it's being iterated.
  3. **Fields are rebuilt**: population, magic, smog, jobs and so on as numpy grids. Neighborhood sums use 2D cumulative sums, so each year costs O(agents + cells) and doesn't depend on population density.
  4. Factories run, break down or collapse; new ones are founded.
  5. Politics runs per realm: rulers, reforms, unrest, coups, revolutions.
  6. A `DataCollector` records the year's stats.
- **Behavior lives in data where possible** (`PARAMS`, `GOVERNMENTS`), so most tuning means editing numbers, not logic.
- **Seeded and reproducible:** the same seed and settings give the same history.

Libraries: `mesa`, `numpy`, `matplotlib`, `opensimplex`.

### Lessons learned while tuning
- **Positive feedback loops run away.** In the first version, factories bred technologists who built more factories until the whole map was industrial. Every loop needs a counterweight.
- **Rules built on averages break at scale.** v1 required a high *average* tech aptitude nearby to build a factory. At high population, local averages collapse toward the mean, so factories stopped appearing entirely. Counts and rates scale; averages don't.
- **Tipping points are sharp.** One setting (how much mage rule suppresses technology) flipped outcomes from "never revolts" at 0.25 to "nearly always revolts" at 0.4.
- **One run is an anecdote.** Changing any setting reshuffles every random roll after it, so differences between single runs are mostly noise. Compare settings across 10+ seeds.

---

## Versions

| File | What it added |
|---|---|
| `arcanum_sim.py` (v1) | One magic-to-tech aptitude axis, conformity, factories, smog, ley sites |
| `arcanum_v2.py` | Genetics, births and deaths, magic breaks machines, two realms, persecution, coups, revolutions |
| `arcanum_v3.py` | Generated continent, five realms, classes, academies, four governments, labor movement |

---

## Roadmap

- **Interface.** A dashboard (probably Streamlit to start) with settings sliders, a year slider that scrubs the map through history, charts, and a searchable chronicle.
- **v4: characters and events.** Heads of state and advisors with traits and opinions of each other, family trees (NetworkX), and random events (plague, famine, invention, assassination, succession crisis) written as data tables.
- **Riots vs. rebellions vs. revolutions.** A riot is a burst of rage (a threshold cascade); a rebellion rejects a ruler; a revolution rejects the system and is led by counter-elites. Mass action should have a high bar.
- **Economy and inequality.** Wages, rents, profits, prices, trade, and an inequality score per realm that rises with early industrialization.
- **War.** Abstract battles based on Lanchester's laws (massed firepower beats elites), mages as area power that makes guns misfire nearby, and wars of attrition vs. decisive battles.
- **Reference tables.** Causes of war 1700–1919 and the era's raw resources, as CSVs the sim reads.
- **Gameplay?** Still open. It could stay an observer sim, or the player could take a seat in it: a realm's government (grand strategy), a mage house across generations (dynasty), or one character in the living world (roguelike / RPG).

---

## Where a front-end developer could help

Right now the "view" is a static matplotlib PNG. The model is already separate from its rendering, so a web front end is a natural next layer:

- The sim could export **per-year JSON snapshots**: map layers (terrain, realm borders, smog), people's positions and roles, factories, mages, realm stats and the chronicle.
- A browser app could then offer:
  - a timeline scrubber that replays 250 years on a canvas or WebGL map
  - clickable realms, academies and characters
  - interactive charts
  - a family-tree and court graph
  - a filterable chronicle linked to the map

An early idea for a snapshot:

```json
{
  "year": 1850,
  "realms": [{"id": 3, "name": "Talvaren", "gov": "Commune", "labor": 0.62, "serfdom": false}],
  "factories": [{"x": 31, "y": 17, "condition": 0.8}],
  "mages": [{"name": "Veywen Ironholm", "x": 52, "y": 6, "power": 3.4, "temperament": "predatory"}],
  "events": ["UPRISING: the workers seize power. Talvaren becomes: Commune."]
}
```
