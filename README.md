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

Options: `--seed 3` for another world, `--pop 40000` for more people, `--years 120` for a shorter run, `--json` to also write the viewer's data as JSON (see [below](#where-a-front-end-developer-could-help)), `--no-open` to skip opening the browser.

With the defaults (20,000 people, 250 years) a run takes a minute or two (about 0.3 seconds per simulated year at 40,000 people, 0.8 at 100,000). It writes four files **next to the script** and opens the viewer in your browser:

- `arcanum_v4_seed7_viewer.html`: the replay viewer (below). One file, no server, works offline
- `arcanum_v4_seed7_run.png`: the report figure
- `arcanum_v4_seed7_chronicle.txt`: the history, decade by decade, with what the hindsight pass found
- `arcanum_v4_seed7_episodes.csv`: every episode with its features, label and cluster (open it in Excel)

---

## The viewer: watch it happen, then see what it was

![The viewer in 1810: a rising in Rhunvaren six years in (hatched provinces are held by rebels), provisionally a civil war, with what history so far says it will become; hindsight will call it a revolution](docs/viewer.png)

The viewer replays the run year by year, a season at a time. Press play (or space) and history unfolds at 2 years a second; drag the timeline to go anywhere. A ready-made one for the default world is in [`docs/arcanum_v4_seed7_viewer.html`](docs/arcanum_v4_seed7_viewer.html): download it and open it in a browser.

- **The map** shows each year as it was: realms and their borders, provinces held by rebels or occupied in war (hatched), and the acts of the last two years (crowds, riots, battles, seizures of power, bandit raids, magic) fading as they age. Ten modes: realms, rule (government), people, bread (its price against the usual, famine hatched), trade (the year's biggest cargoes), the state's reach, unrest, mills and magic (firms, mines, mages, academies, smoke), faith, schooling.
- **Foresight, then hindsight.** While something is happening, nobody knows what it is. An episode under way is just "Trouble in Ashmark, Rhunvaren", with a provisional label that is re-judged every season from what has happened so far (`rebellion? → civil war?`) and a forecast from history so far: what the earlier episodes most like it at the same age turned into ("civil war 58%"). When it ends, hindsight names it and says why: "the Traditionalist Revolution of 1804 in Rhunvaren", a revolution, because the junta gave way to a monarchy. On the timeline, episodes sit in the lane of their current label and move when they're relabelled. In the default world the halfway forecast names the final kind 58% of the time, against 26% for always guessing the commonest kind.
- **Panels:** *Now* (what's under way, wars, what hindsight just named, the realms, the tally so far), *Inspect* (click a province, a realm or an episode), *Chronicle*, *Trends* (twelve measures up to the current year) and the *Verdict* once the run is over: the eras, the kinds of upheaval, foresight against hindsight, and the scorecard.
- **Show the future** switches the suspense off: the whole timeline, the full trends and the verdict.

---

## A taste of the output

From the chronicle of one run (seed 7, 20,000 people):

```
== the 1800s  ·  An Age of Machines ====================
  1800  Peace between Calesse and Ashoria: Ashoria takes 1 province.
  1801  Ashoria declares war on Calesse.
  1802  Prospectors find a rich iron deposit in Thalost.
  1802  Ivo Hawholm founds the Falgard Loyal Restoration (traditionalist).
  1805  Prospectors find a rich coal deposit in Mormark.
  1806  Perus Redhollow of Calesse combines the drained drill seed and the powered frame engine into the seed plough.
  1806  Edan Blackward raises 95 in Renwick, claiming the throne.
  1807  Peace between Wesenne and Falgard: Falgard takes 1 province.
  1807  Falgard declares war on Ashoria.
  1807  Peace between Calesse and Ashoria: Ashoria takes 2 provinces.
  1808  The Kingdom of Wesenne is no more (lost all its lands).
  1808  Peace between Ashoria and Falgard: no lands change hands.
  1808  Falgard declares war on Calesse.
  1809  Peace between Calesse and Falgard: Falgard takes 1 province.
  1809  Helys Frostwick founds the Rhunvaren Loyal Restoration (traditionalist).
   In hindsight:
   * The Traditionalist Revolution of 1804 in Rhunvaren — revolution: 462 at its height; 338 dead; across 8 provinces; 10 years; led by members of the elite. Junta gave way to Monarchy.
   * The Rhunvaren Civil War (1800–1803) — civil war: 251 at its height; 89 dead; across 4 provinces; 4 years; led by members of the elite.
   * The War of Ashoria and Calesse — war: 5 battles, 17 dead; 2 provinces changed hands, Ashoria the gainer.
   * also 2 wars, 1 mage terror, 1 witch-hunt, 1 riots, 1 riot
   * The Eskaine Famine of 1809–1810: 39 starved in 3 provinces (war).
   * The Kelholt Famine of 1809–1812: 39 starved in 4 provinces (war).
   * The Eskaine Famine of 1801–1802: 33 starved in 2 provinces (poverty).
   * and 3 smaller famines
   * bandits plagued the roads (8 outbreaks of brigandage)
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
| `arcanum4/report.py` | The figure, the chronicle and the CSV export |
| `arcanum4/viewer.py`, `viewer.html` | The replay viewer: the data it needs, and the page itself |
| `tools/seeds.py` | Runs many worlds in parallel and reports how often each scorecard item holds: how to judge a tuning change |

Libraries: numpy, scipy, scikit-learn, networkx, matplotlib, opensimplex.

---

## Where a front-end developer could help

The model is fully separate from its rendering. `arcanum4/viewer.py` packs a run into one JSON document, and `arcanum4/viewer.html` (plain HTML, CSS and JavaScript, no libraries) is the reference front end that reads it. `python arcanum_v4.py --json` also writes the JSON on its own (`arcanum_v4_seed7_world.json`): an array with one section per line, `{"k": name, "v": value}`:

- `meta`: seed, years, map size, seasons per year, the names of act kinds, governments, religions and label groups
- `map`: terrain, province and river grids (flat, cell = x × height + y), province names, capitals and neighbours, deposits with the year each was found, academies
- `realms` and `realmYears`: every realm's life, lineage, governments and rulers; each year, each realm's government, people, provinces, soldiers, revenue, debt, legitimacy, ruler, wars and policies
- `frames`: each year, a few integers per province: owner, people, bread price, the state's reach, unrest, famine deaths, murders, firms, share working for firms or on farms, literacy, mages, faith, rebel holder, occupier, bandits, smoke, plus the year's biggest trade flows
- `acts`: every act of the record (season, cell, kind, size, deaths, episode)
- `episodes`: everything the hindsight pass found, with its label and why, its running labels while it lasted and the forecasts made of it
- `series`, `eras`, `econ` (famines and crises), `notes` (the chronicle), `typology`, `foresight`, `scorecard`

A 3D map, a game client or a newspaper generator could be built on the same file.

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
- **Mechanisms need the right quantity to act on.** Couples now stop having children once they have the family they want, as historians found they did. The first version counted only children under 16, so mothers of grown-up children never felt "done" and the population grew fortyfold. Counting every living child, and letting the wanted size fall with schooling, town life and the survival of children, gave every seed a demographic transition.

---

## Roadmap

- **Interface.** The viewer is the first version: watch, scrub, inspect. Next: follow a person or a house through the years, and a newspaper of each year written from the record.
- **Taking part.** The player as someone inside the history, not above it (see `docs/EMERGENCE_DIRECTION.md`).
- **More of the person.** Likes and dislikes, richer loyalty and trust, memories of particular events.
- **Reference tables.** Causes of war 1700–1919 and the era's raw resources, as data the sim reads.
- **Scale.** The engine is vectorized; the next step is profiling at 100,000+ people.
- **Gameplay?** Still open. It could stay an observer sim, or the player could take a seat in it: a realm's government (grand strategy), a mage house across generations (dynasty), or one character in the living world.
