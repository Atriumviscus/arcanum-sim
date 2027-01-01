"""Run many worlds and compare them: the way to judge a tuning change (never trust one seed).

    python tools/seeds.py                 seeds 1-10, 10,000 people, 250 years, all CPU cores
    python tools/seeds.py --seeds 1-20 --pop 5000 --years 150

Prints one line per seed (population, life expectancy, fertility, famine, real wage, homicide,
farm share, literacy, inventions, defaults, regime changes, scorecard) and then how often each
scorecard regularity was reproduced across the seeds."""

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def one(args):
    seed, pop, years = args
    import warnings
    warnings.simplefilter("ignore")
    import numpy as np
    from arcanum4 import analysis
    from arcanum4.sim import Sim
    t = time.time()
    try:
        S = Sim(seed=seed, start_population=pop, years=years)
        S.run(years, progress=False)
        R = analysis.analyze(S)
    except Exception as ex:                      # a crash is a finding too
        import traceback
        return dict(seed=seed, error=traceback.format_exc())
    sr = S.stats.series

    def at(k):
        v = np.array(sr[k], float)
        return float(v[:10].mean()), float(v[len(v) // 2 - 5:len(v) // 2 + 5].mean()), float(v[-10:].mean())
    return dict(seed=seed, secs=time.time() - t, series={k: at(k) for k in (
        "population", "life_expectancy", "tfr", "famine_deaths", "real_wage", "homicide_rate", "farm_share",
        "literacy", "inventions", "states")},
        defaults=sum(1 for c in S.log.changes if c["kind"] == "default"),
        regimes=sum(1 for c in S.log.changes if c["kind"] == "government"),
        cards=[(c["name"], bool(c["ok"])) for c in R["scorecard"]],
        labels=Counter(e["label"] for e in R["episodes"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-10", help="e.g. 1-10 or 3,5,8")
    ap.add_argument("--pop", type=int, default=10000)
    ap.add_argument("--years", type=int, default=250)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    if "-" in a.seeds:
        lo, hi = a.seeds.split("-")
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = [int(s) for s in a.seeds.split(",")]
    print(f"{len(seeds)} worlds × {a.pop:,} people × {a.years} years on {a.workers} cores")
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(one, [(s, a.pop, a.years) for s in seeds]))
    ok, tot, labels = Counter(), Counter(), Counter()
    for r in results:
        if "error" in r:
            print(f"seed {r['seed']:3d}  CRASHED\n{r['error']}")
            continue
        s = r["series"]
        f = lambda k, i, fmt="{:.0f}": fmt.format(s[k][i])
        n_ok = sum(c[1] for c in r["cards"])
        print(f"seed {r['seed']:3d} {r['secs']:4.0f}s  pop {s['population'][0] / 1e3:.1f}→{s['population'][2] / 1e3:.1f}k"
              f"  e0 {f('life_expectancy', 0)}→{f('life_expectancy', 2)}  tfr {f('tfr', 0, '{:.1f}')}→{f('tfr', 2, '{:.1f}')}"
              f"  famine {f('famine_deaths', 0)}→{f('famine_deaths', 2)}/yr  real wage ×{s['real_wage'][2] / max(s['real_wage'][0], 1e-6):.1f}"
              f"  homicide {f('homicide_rate', 0)}→{f('homicide_rate', 2)}  farm {s['farm_share'][0]:.0%}→{s['farm_share'][2]:.0%}"
              f"  literacy {s['literacy'][2]:.0%}  inventions {f('inventions', 2)}  defaults {r['defaults']}"
              f"  regimes {r['regimes']}  scorecard {n_ok}/{len(r['cards'])}")
        for name, good in r["cards"]:
            tot[name] += 1
            ok[name] += good
        labels.update(r["labels"])
    print("\nScorecard across seeds:")
    for name in tot:
        print(f"  {ok[name]:2d}/{tot[name]:<2d} {name}")
    print("\nEpisodes found, all seeds:", ", ".join(f"{n} {k}" for k, n in labels.most_common()))


if __name__ == "__main__":
    main()
