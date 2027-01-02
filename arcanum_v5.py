"""Arcanum v5: a history that nobody wrote.

Individuals farm, work, trade, marry, inherit, study magic, invent, riot and fight; noble
houses, crowns, churches, firms, academies, gangs, parties and states rise and fall. Nothing is scripted. When the run ends, a
hindsight pass reads the raw record and finds the episodes (riots, rebellions, revolutions, wars,
famines...), names and classifies them, cuts the period into eras, and checks the simulated
history against regularities found in real history.

    python arcanum_v5.py                        seed 7, 9,000 people, 1400-2000 (about three minutes)
    python arcanum_v5.py --seed 3 --pop 15000   another world, more people (slower)
    python arcanum_v5.py --start 1750           the shorter history: 20,000 people, 1750-2000
    python arcanum_v5.py --years 150 --json     a shorter run, plus the viewer's data as JSON

Outputs are written next to this script:
    arcanum_v5_seed7_viewer.html    the replay viewer: open it in a browser and press play
    arcanum_v5_seed7_run.png        the report figure
    arcanum_v5_seed7_chronicle.txt  the chronicle (the main way to see what happened)
    arcanum_v5_seed7_episodes.csv   every episode with its features, label and cluster
"""

import argparse
import os
import time

from arcanum5 import analysis, report, viewer
from arcanum5.sim import Sim


def main():
    ap = argparse.ArgumentParser(description="Arcanum v5: crowns, houses and six centuries of emergent history")
    ap.add_argument("--seed", type=int, default=7, help="which world (default 7)")
    ap.add_argument("--start", type=int, default=1400, choices=[1400, 1750],
                    help="the first year: 1400 (default, six centuries) or 1750 (the shorter, later history)")
    ap.add_argument("--pop", type=int, default=None, help="people at the start (default 9,000 in 1400; 20,000 in 1750)")
    ap.add_argument("--years", type=int, default=None, help="years to run (default: to the year 2000)")
    ap.add_argument("--json", action="store_true", help="also write the viewer's data as JSON (world.json)")
    ap.add_argument("--out", default=None, help="folder for the outputs (default: next to this script)")
    ap.add_argument("--no-open", action="store_true", help="don't open the viewer in a browser when done")
    args = ap.parse_args()

    out = args.out or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"arcanum_v5_seed{args.seed}")
    kw = dict(seed=args.seed, start_year=args.start)
    if args.pop:
        kw["start_population"] = args.pop
    if args.years:
        kw["years"] = args.years
    t0 = time.time()
    S = Sim(**kw)
    years = S.P["years"]
    print(f"Arcanum v5 · seed {args.seed} · {S.P['start_population']:,} people · {args.start}–{args.start + years}")
    print(f"  world built: {S.world.n_prov} provinces, {len(S.states)} realms ({time.time() - t0:.0f}s)")
    S.run(years)
    print("  reading the record in hindsight ...")
    R = analysis.analyze(S)
    report.figure(S, R, base + "_run.png")
    report.chronicle(S, R, base + "_chronicle.txt")
    report.episodes_csv(S, R, base + "_episodes.csv")
    viewer.write(S, R, base + "_viewer.html")
    if args.json:
        viewer.write_data(S, R, base + "_world.json")

    print()
    print("Eras:")
    for er in R["eras"]:
        print(f"  {er['start']}–{er['end']}  {er['name']}")
    print("Most significant episodes:")
    for e in sorted(R["episodes"], key=lambda e: -e["significance"])[:8]:
        print(f"  {e['start_year']}  {e['name']}  ({e['label']}, {e['deaths']:,} dead)")
    ok = sum(c["ok"] for c in R["scorecard"])
    print(f"Scorecard: {ok} of {len(R['scorecard'])} historical regularities reproduced.")
    print(f"Done in {time.time() - t0:.0f}s. Wrote {base}_viewer.html, _run.png, _chronicle.txt, _episodes.csv"
          + (", _world.json" if args.json else ""))
    if not args.no_open:
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(base + "_viewer.html"))


if __name__ == "__main__":
    main()
