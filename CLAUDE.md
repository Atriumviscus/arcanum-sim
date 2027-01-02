# Notes for Claude

This is Aaron's Arcanum-style history simulation: crowns and noble houses, magic, and the long road
from the late middle ages to industry. Read `docs/EMERGENCE_DIRECTION.md` before changing mechanics
(the design, the findings, what's next) and `docs/DESIGN_NOTES.md` for the history of v1–v3.

## About Aaron
- Quality / BI analyst, not a professional programmer. Explain code changes in plain terms.
- Loves systems, emergent complexity and historical realism (Paradox, Dwarf Fortress, Crusader Kings, Arcanum).
- Wants realism mechanics added when there's an opportunity. Say what you added and why, with the historical parallel.
- Wants history to *emerge* from individuals and institutions and be classified afterwards, not scripted
  by rules like "if unrest > X then revolution".
- Wants the nobility (landholdings, titles, families, inheritance) to drive most wars and much of
  governance, with unrest and uprisings moving less, especially before the modern age.
- No Tolkien-style fantasy races. If peoples ever differ, let it emerge (e.g. from ley-site lineages).

## Running
- `python arcanum_v5.py` (latest; `--seed`, `--start 1400|1750`, `--pop`, `--years`, `--json`, `--no-open`).
  The default is seed 7, 9,000 people, 1400–2000, about three minutes. Writes the viewer
  (`arcanum_v5_seed7_viewer.html`, opened in the browser), PNG, chronicle and episodes CSV next to the
  script. `arcanum_v4.py` (1750–2000, no nobility) and v1–v3 still run.
- `python tools/seeds.py` runs many worlds in parallel and prints the comparison table.
- Dependencies: `pip install -r requirements.txt` (numpy, scipy, scikit-learn, networkx, matplotlib,
  opensimplex; not Mesa).

## v5 layout (`arcanum5/`)
- `sim.py` runs the clock: 4 ticks (seasons) a year for fast things (markets, moods, crowds, battles,
  levies going home), yearly for slow ones (births, deaths, jobs, firms, inventions, inheritance,
  politics). Before year one it runs `settle()`: the economy alone for 40 years, so prices and trades
  start at rest.
- `config.py`: `PARAMS`, `ERA_PRESETS` (what the world is like in 1400 or 1750; the start year picks
  one), `GOVERNMENTS`.
- People are numpy columns (`people.py`, struct of arrays); references between people use `pid`.
  Organizations (states, houses, firms, churches, academies, bands) are Python objects (`orgs.py`).
- `nobility.py`: manors, counties, houses, the register of kin (`S.peer`, kept after death), succession
  laws, claims, marriages, regencies, unions of crowns, crown authority, grants, levies, barons'
  revolts, private wars. `faith.py`: schism and princes taking church lands.
- `conflict.py`: wars start from claims (`wars()`), end on their aims (`make_peace()`); commoners rise
  for redress (`redress()`, `concede()`); usurpation in kingdoms.
- `tech.py`: generated technology; in a 1400 world the tier-1 "milestones" (printing press, musket,
  pump...) must be found, and how much inventive effort bears fruit depends on literacy (`know()`).
- `eventlog.py` records acts, institutional changes and notes without interpretation.
- `analysis.py` reads the record afterwards: episodes, labels, clusters, eras, factions, scorecard.
- `report.py` writes the figure, chronicle and exports.
- `viewer.py` packs a run into the JSON the viewer reads (one section per line; this is the contract for
  any front end), and `viewer.html` is the viewer: plain HTML, CSS and JavaScript, no libraries. The data
  is embedded for offline use; a published copy fetches `world.json` beside it.
- `stats.frame()` records what the map shows each year (a few small integers per province). When you add
  a mechanic worth seeing, add it there and to the viewer (a map mode, a legend line, an inspector fact).
- The viewer shows foresight before hindsight: while an episode is under way it gets a running label
  (re-judged from what has happened so far) and a forecast from episodes that had already ended
  (`analysis.foresight`). Never let the viewer show a final label, name or outcome before the episode
  ends unless "Show the future" is on. The same goes for houses: a family tree shows only people born
  by the current year.

## Conventions
- Each major version is a new file or package; keep older versions runnable.
- Settings live in `PARAMS` / `ERA_PRESETS` (`config.py`); behavior tables (like `GOVERNMENTS`) live in
  data, not logic.
- Rules act on arrays (`people.wealth[poor] += ...`), not per-person loops. Neighborhood effects use
  fields (`box_sum`) or the sparse social network, not per-agent neighbor queries. Houses and states
  are few, so loops over them are fine.
- Money is conserved: every payment has a payer and a payee (only gold mines and the mint create it).
  When adding a cost, route it somewhere (`invest_spend`, wages, a treasury). Leaks caused deflation
  spirals before.
- Sums of money written into rules must move with the cost of living: multiply by `S.coin` (or use
  `S.cpi`). Over six centuries the price level moves a lot, and a fixed "25 crowns" silently switched
  whole mechanisms off.
- No event is scripted or dated. Add mechanisms that act on individuals and institutions; let the
  analysis name what happened. (The printing press is found when someone finds it.)
- **Judge any tuning change across 10+ seeds**, not one run, using `tools/seeds.py`, the scorecard and
  the series. Worlds differ a lot: some industrialise in 1700, some in 1900, some never. Watch for
  runaway feedback loops (literacy → invention → wealth → literacy is one) and for rules based on
  averages or nominal prices that break at scale.
- Keep the chronicle and the viewer readable: they're how Aaron sees what the sim did. After changing the
  viewer, open it in headless Chrome (Playwright and `/usr/bin/google-chrome` are in the sandbox), check
  the console for errors and look at screenshots at desktop and phone widths.
- Update `docs/EMERGENCE_DIRECTION.md` when decisions or findings change.
