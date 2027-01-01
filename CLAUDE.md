# Notes for Claude

This is Aaron's Arcanum-style history simulation (magic vs. the Industrial Revolution). Read
`docs/EMERGENCE_DIRECTION.md` before changing v4 mechanics (the design, the findings, what's next)
and `docs/DESIGN_NOTES.md` for the history of v1–v3.

## About Aaron
- Quality / BI analyst, not a professional programmer. Explain code changes in plain terms.
- Loves systems, emergent complexity and historical realism (Paradox, Dwarf Fortress, Crusader Kings, Arcanum).
- Wants realism mechanics added when there's an opportunity. Say what you added and why, with the historical parallel.
- Wants history to *emerge* from individuals and institutions and be classified afterwards, not scripted
  by rules like "if unrest > X then revolution".

## Running
- `python arcanum_v4.py` (latest; `--seed`, `--pop`, `--years`, `--json`, `--no-open`). Writes the viewer
  (`arcanum_v4_seed7_viewer.html`, opened in the browser), PNG, chronicle and episodes CSV next to the
  script. v1–v3 (`arcanum_sim.py`, `arcanum_v2.py`, `arcanum_v3.py`) still run.
- Dependencies: `pip install -r requirements.txt`. v4 needs numpy, scipy, scikit-learn, networkx,
  matplotlib, opensimplex (not Mesa).

## v4 layout (`arcanum4/`)
- `sim.py` runs the clock: 4 ticks (seasons) a year for fast things (markets, moods, crowds, battles),
  yearly for slow ones (births, deaths, jobs, firms, inventions, politics).
- People are numpy columns (`people.py`, struct of arrays); references between people use `pid`.
  Organizations (states, firms, churches, academies, bands) are Python objects (`orgs.py`).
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
  ends unless "Show the future" is on.

## Conventions
- Each major version is a new file or package; keep older versions runnable.
- Settings live in `PARAMS` (`config.py`); behavior tables (like `GOVERNMENTS`) live in data, not logic.
- Rules act on arrays (`people.wealth[poor] += ...`), not per-person loops. Neighborhood effects use
  fields (`box_sum`) or the sparse social network, not per-agent neighbor queries.
- Money is conserved: every payment has a payer and a payee (only gold mines and the mint create it).
  When adding a cost, route it somewhere (`invest_spend`, wages, a treasury). Leaks caused deflation
  spirals before.
- No event is scripted. Add mechanisms that act on individuals and institutions; let the analysis name
  what happened.
- **Judge any tuning change across 10+ seeds**, not one run, using the scorecard and the series. Watch
  for runaway feedback loops and for rules based on averages or nominal prices that break at scale.
- Keep the chronicle and the viewer readable: they're how Aaron sees what the sim did. After changing the
  viewer, open it in headless Chrome (Playwright and `/usr/bin/google-chrome` are in the sandbox), check
  the console for errors and look at screenshots at desktop and phone widths.
- Update `docs/EMERGENCE_DIRECTION.md` when decisions or findings change.
