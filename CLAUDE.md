# Notes for Claude

This is Aaron's Arcanum-style agent-based history simulation (Python, Mesa). Read `docs/DESIGN_NOTES.md` before changing mechanics: it holds the design decisions, findings and build order.

## About Aaron
- Quality / BI analyst, not a professional programmer. Explain code changes in plain terms.
- Loves systems, emergent complexity and historical realism (Paradox, Dwarf Fortress, Crusader Kings, Arcanum).
- Wants realism mechanics added when there's an opportunity. Say what you added and why, with the historical parallel.

## Running
- `python arcanum_v3.py` (latest version). Outputs PNG + chronicle next to the script.
- Dependencies: `pip install -r requirements.txt`.

## Conventions
- Each major version is a new file (`arcanum_vN.py`); keep older versions runnable.
- Settings live in `PARAMS`; behavior tables (like `GOVERNMENTS`) live in data, not logic.
- One step = one year. Queue births/deaths and apply them after agents act. Use numpy fields (`box_sum`) for neighborhood effects instead of per-agent neighbor queries.
- **Judge any tuning change across 10+ seeds**, not one run. Watch for runaway feedback loops and for rules based on averages that break at scale.
- Keep the chronicle readable: it's the main way to see what the sim did.
- Update `docs/DESIGN_NOTES.md` when decisions or findings change.
