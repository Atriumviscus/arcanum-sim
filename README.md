# Arcanum Sim

**A procedural history generator: magic vs. the Industrial Revolution.**

A simulation of a fantasy continent from 1750 to 2000. Tens of thousands of individual people are born, inherit traits, farm, work, trade, marry, study magic, invent, riot, fight and die. Firms, churches, academies, gangs, parties and states form out of what those people do, and rise and fall with them.

Nothing is scripted. There is no rule that says "when unrest is high, a revolution happens". The simulation only moves people, goods and money and writes down small acts: a crowd gathers in a town, soldiers fire on it, a band seizes a province, a battle is fought. When the run ends, a **hindsight pass** reads that record the way a historian would. It finds the episodes, names them ("the Liberal Revolution of 1918 in Osthal", "the Talvaren Famine of 1751–1754"), labels them, cuts the 250 years into eras, and checks whether this invented history behaves like real history.

It's inspired by *Arcanum: Of Steamworks and Magick Obscura*, *Dwarf Fortress* (its world generation and legends), *Crusader Kings* and *Victoria*. The real interest is in **systems**: simple rules that interact to produce surprising, believable history.

![A 250-year run: realms at the start, middle and end, where people live, population, births and deaths, real wages, homicide, every episode found in hindsight, governments and inventions](docs/screenshot.png)

---

## Quick start

Requires Python 3.12+.

```bash
pip install -r requirements.txt
python arcanum_v4.py
```

Options: `--seed 3` for another world, `--pop 40000` for more people, `--years 120` for a shorter run, `--json` for a JSON export (see [below](#where-a-front-end-developer-could-help)).

With the defaults (20,000 people, 250 years) a run takes a minute or two (about 0.3 seconds per simulated year at 40,000 people, 0.8 at 100,000). It writes three files **next to the script** and opens the figure on Windows:

- `arcanum_v4_seed7_run.png`: the report figure
- `arcanum_v4_seed7_chronicle.txt`: the history, decade by decade, with what the hindsight pass found
- `arcanum_v4_seed7_episodes.csv`: every episode with its features, label and cluster (open it in Excel)

---

## A taste of the output

From the chronicle of one run (seed 7, 20,000 people):

```
== the 1860s  ·  An Age of Strife ====================
  1860  Halian Larkcrest of Falgard combines the metalled wagon and the paddle carbine clipper into the sprung carriage.
  1860  Ashoria: Monarchy gives way to Junta (coup by General Marian Wyrmspire).
  1860  Peace between Falgard and Calesse: Falgard takes 4 provinces.
  1861  Wilor Brookford, leader of Brookford's rising, is executed.
  1861  Ostthal breaks away from Rhunvaren under Raa Valecote (Theocracy).
  1861  Faeys Ravenholm raises 86 in Malgard, claiming faith.
  1861  Socialist ideas take root in Ostthal.
  1862  Peace between Osthal and Falgard: Osthal takes 2 provinces, Falgard takes 2 provinces.
  1862  Osthal declares war on Calesse.
  1864  Faeys Ravenholm, leader of Ravenholm's rising, is executed.
  1866  Aeine Hawford of Osthal combines the metalled wagon and the sprung locomotive into the iron-railed wagon carriage.
  1866  Rhunvaren: Monarchy gives way to Junta (coup by General Rasald Elderwood).
  1866  Eline Goldwood founds the Ostthal Reform League (liberal).
  1867  Ulo Mireholm, leader of Mireholm's rising, is executed.
  1867  Yselle Larkbrook founds the Rhunvaren Loyal Restoration (traditionalist).
  1869  Ashoria defaults on 29 crowns of debt; its creditors are ruined.
  1860s Heloria drove out 3 mages over the decade.
  1860s Falgard drove out 69 mages over the decade.
   In hindsight:
   * The Rhunvaren Civil War (1868–1898) — civil war: 1,392 at its height; 2,166 dead; across 5 provinces; 30 years; led by members of the elite; after the treasury defaulted; in wartime. Junta gave way to Monarchy; followed by mage expulsion.
   * The Ashmark Mage Terror of 1868–1877 — mage terror: 176 at its height; 148 dead; 9 years; after the treasury defaulted.
   * also 5 coups, 1 war, 1 bread riot
   * The Ashholt Famine of 1861–1871: 151 starved in 5 provinces (war).
   * The Ashholt Famine of 1868–1871: 72 starved in 3 provinces (war).
   * The Pelaine Famine of 1867–1869: 63 starved in 4 provinces (grain exported while people starved).
   * and 12 smaller famines
```

---

## How v4 works

### People are rows, not objects
Everyone alive is stored as columns of numbers: one numpy array per attribute (age, skills, wealth, personality, faith, grievance, loyalty, trauma...), and row *i* of every array is the same person. A rule is written once and applied to everyone at the same time:

```python
poor = people.wealth < 1
people.grievance[poor] += 0.05
```

This is *data-oriented design* (the way game engines store entities). Benchmarked at one million people, it was 16× faster and 10× smaller in memory than one Python object per person. References between people (mother, spouse, patron) use a permanent id, so they survive when the dead are removed each year.

Each person has inherited traits (magical attunement, ingenuity, HEXACO personality), a life history (schooling, nutrition as a child, trauma, whom they trust) and a place in the world (household, job, employer, patron, party). Elites are not placed. Anyone whose wealth, office, skill, magic or following puts them near the top becomes notable, and ordinary people attach to patrons who can protect and feed them.

### Time
A year has four seasons. Fast things happen every season: markets clear, moods shift, crowds gather, battles are fought. Slow things happen once a year: births and deaths, marriages, schooling, job changes, firms opening and closing, inventions, politics.

### The economy
- Every province has a market with a dealer who buys at the bid and sells at the ask. Prices move with how many seasons of demand are in stock. Grain is harvested once a year and has to last, so prices climb before the harvest.
- Farm families pay their dues in grain, keep a year's food and sell the rest. A household that can't afford bread goes hungry even when the market has grain. Famine happens amid plenty, as Amartya Sen showed for Bengal in 1943.
- Coal, iron and gold lie in deposits that are found by accident or by prospectors. Entrepreneurs found workshops and mines where their neighbours' books look good, and firms grow, cut back or go bankrupt. Everyone builds in a boom, so the glut arrives together.
- Money is conserved. Every payment has a payer and a payee; only gold mines and a soft "mint" (standing in for bank credit) create it.
- Also: merchants and carters move goods between provinces; a parish poor rate and church charity; harvest wages paid in grain; a service sector (domestic servants, shops) paid by the better-off; households that emigrate overseas when times are hard.

### States, elites and unrest
- States have a real budget: taxes, rents, soldiers, officials, schools, and debts they can default on. Their **capacity** (how far they actually reach into each province) comes from officials and loyal soldiers on the ground.
- Grievance builds from hunger, persecution, debt, violence and unpaid wages. Whether someone joins a crowd is a **threshold** decision (Mark Granovetter): each person joins once enough of their neighbours and contacts have. Most grievance never turns into action.
- When a crowd forms, the state decides between concessions and force, and each soldier decides whether to obey. Regimes fall when the people with guns stop defending them.
- Rebel bands, parties with ideologies (liberal, socialist, zealot, arcanist), coups, secessions, warlords who become dynasties (Mancur Olson's "stationary bandit") and wars between realms all come out of this.

### Magic and technology
- Magic is innate, rare and doesn't scale; technology is learned, scalable and accumulates. Mages make machines misfire, so industrial states have a reason to zone, expel or hire them.
- **Technology is generated, not unlocked.** The world starts with a vocabulary of materials and principles (iron, coal, the wheel, herbalism, geometry...). Inventors combine things their realm knows, steered by whatever hurts most right now: dear bread, dear fuel, plague, war, mages wrecking the works (induced innovation). Each combination that works becomes a new building block (W. Brian Arthur's combinatorial evolution). Whether a pair works is fixed for the world, so two realms can make the same invention independently.

### Hindsight: finding out what happened
1. **Episodes.** Acts close together in space and time, or carried out by the same movement, are joined into one episode (acts are nodes of a graph; episodes are its connected components).
2. **Labels.** Each episode is described by its features (size, deaths, duration, spread, organization, leadership, what changed afterwards, whether bread was dear) and labelled by explicit rules built from these definitions:

   | Label | Definition |
   |---|---|
   | riot | a mass outpouring of violent rage |
   | rebellion | a rejection of the ruling authority |
   | revolution | a rejection of a system, usually led by a vanguard of other elites |

   Plus bread riots, strikes, pogroms, witch-hunts, coups, civil wars, secessions, wars between realms, and economic episodes (famines, panics, debt crises).
3. **Types.** Separately, the same features are clustered with no labels at all (k-means). If the clusters line up with the rule labels, the definitions carve history at its joints. If not, the data point at a kind of event we have no word for yet.
4. **Eras.** The key yearly series are cut where they change course (change-point segmentation), and each era is named after what set it apart ("An Age of Hunger", "An Age of Machines").
5. **Factions.** The web of patrons, clients and kin among each realm's notables is split into communities (Louvain).
6. **Scorecard.** Fifteen regularities from real history are checked: Malthusian wages before industry and the escape after it, the demographic transition, the long decline of homicide (Manuel Eisner), markets converging, famines amid plenty, revolt being rare, revolutions following bankruptcy and war (Theda Skocpol), heavy-tailed wealth and war deaths, status persisting across generations (Gregory Clark), multiple discovery, accelerating invention, Zipf's law.

---

## Code map

| File | What it does |
|---|---|
| `arcanum_v4.py` | Entry point: runs a world, the hindsight pass and the report |
| `arcanum4/config.py` | Every setting (`PARAMS`) and the behavior tables (`GOVERNMENTS`, occupations, skills) |
| `arcanum4/world.py` | Terrain, rivers, provinces, deposits, transport costs |
| `arcanum4/people.py` | The people arrays |
| `arcanum4/orgs.py` | States, firms, churches, academies, bands |
| `arcanum4/init.py` | The world in 1750 |
| `arcanum4/sim.py` | The clock: what runs each season and each year |
| `arcanum4/economy.py`, `markets.py`, `labor.py` | Markets, harvests, consumption, wages, firms, jobs, migration |
| `arcanum4/demography.py` | Births, deaths, marriage, inheritance, schooling, emigration |
| `arcanum4/politics.py`, `elites.py` | State capacity, budgets, rulers, policies, notables and patrons |
| `arcanum4/unrest.py`, `conflict.py` | Beliefs, crime, banditry, crowds, repression, rebellion, coups, war |
| `arcanum4/magic.py`, `tech.py` | Mages and academies; generated technology |
| `arcanum4/eventlog.py`, `stats.py` | The raw record and the yearly measurements |
| `arcanum4/analysis.py` | Hindsight: episodes, labels, clusters, eras, factions, scorecard |
| `arcanum4/report.py` | The figure, the chronicle, the CSV and JSON exports |
| `tools/seeds.py` | Runs many worlds in parallel and reports how often each scorecard item holds: how to judge a tuning change |

Libraries: numpy, scipy, scikit-learn, networkx, matplotlib, opensimplex.

---

## Where a front-end developer could help

The model is fully separate from its rendering, and `python arcanum_v4.py --json` writes `arcanum_v4_seed7_world.json` with:

- `terrain` and `province`: the map grid (cell values), plus `province_names`
- `snapshots`: every 25 years, which realm owns each province and each realm's name and government
- `series`: every yearly measurement (population, prices, real wages, homicide, literacy, governments...)
- `episodes`: everything the hindsight pass found, with dates, deaths, size, place (`x`, `y`, provinces) and label
- `eras`: the named periods

A browser app could replay 250 years on a canvas or WebGL map with a timeline scrubber, highlight episodes on the map as they happen, and link the chronicle to places and dates.

---

## Earlier versions

The first three versions are single files built on [Mesa](https://mesa.readthedocs.io/), Python's agent-based modeling framework, with one Python object per person. Their politics was written as macro rules (if unrest passes a threshold, an uprising happens). v4 replaced that with emergence plus hindsight.

| File | What it added |
|---|---|
| `arcanum_sim.py` (v1) | One magic-to-tech aptitude axis, conformity, factories, smog, ley sites |
| `arcanum_v2.py` | Genetics, births and deaths, magic breaks machines, two realms, persecution, coups, revolutions |
| `arcanum_v3.py` | Generated continent, five realms, classes, academies, four governments, labor movement |
| `arcanum_v4.py` + `arcanum4/` | Emergent engine: people as arrays, seasons, markets, institutions, generated technology, hindsight classification |

Run v3 with `pip install mesa` and `python arcanum_v3.py`.

---

## Lessons learned while tuning

- **Positive feedback loops run away.** In v1, factories bred technologists who built more factories until the whole map was industrial. Every loop needs a counterweight.
- **Rules built on averages break at scale.** v1 required a high *average* tech aptitude nearby to build a factory. At high population, local averages collapse toward the mean, so factories stopped appearing. Counts and rates scale; averages don't.
- **One run is an anecdote.** Changing any setting reshuffles every random roll after it. Compare settings across 10+ seeds.
- **Money must be conserved.** In early v4, market dealers paid for everything offered even when broke, quietly printing money; investment costs vanished instead of paying builders; a household's spending was split using purses that had already been topped up. Each leak produced its own depression or hyperinflation. Every payment now has a payer and a payee.
- **Resources set the clock.** Coal seams sized for a decade ran out before industry could start, and every world sank back into a farming trap. Sized for generations, industry took off.
- **Technology has to stay specialised.** When each invention averaged its parents' strengths, everything drifted toward "industry" and medicine stalled, so no world got its mortality transition. Inventors now work on a specific problem, picked by what hurts.

---

## Roadmap

- **Interface.** A browser viewer on top of the JSON export: scrub the map through time, click episodes and realms.
- **More of the person.** Likes and dislikes, richer loyalty and trust, memories of particular events.
- **Reference tables.** Causes of war 1700–1919 and the era's raw resources, as data the sim reads.
- **Scale.** The engine is vectorized; the next step is profiling at 100,000+ people.
- **Gameplay?** Still open. It could stay an observer sim, or the player could take a seat in it: a realm's government (grand strategy), a mage house across generations (dynasty), or one character in the living world.
