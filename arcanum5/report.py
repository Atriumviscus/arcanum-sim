"""Outputs: the report figure, the chronicle, and tables for spreadsheets or a web viewer.

Everything here reads the simulation and the hindsight analysis; nothing changes the world."""

import csv
import json
from collections import Counter, defaultdict

import numpy as np

from .config import GOVERNMENTS, IDEOLOGIES, OCC
from .world import SEA

# Chart palette (validated categorical slots, in fixed order) and chrome.
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GOV_DISPLAY = ["Monarchy", "Council", "Theocracy", "Junta", "Warlord", "Commune", "Mage-ruled"]
GOV_COLOR = {g: SLOTS[i] for i, g in enumerate(GOV_DISPLAY)}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
OCC_NAME = {v: k for k, v in OCC.items()}

LABEL_GROUPS = [
    ("Revolutions, coups", {"revolution", "failed revolution", "restoration", "failed restoration", "coup",
                            "mage coup"}),
    ("Rebellions", {"rebellion", "civil war", "peasant revolt", "secessionist revolt", "war of independence",
                    "dynastic war", "barons' revolt"}),
    ("Riots, strikes", {"riot", "riots", "bread riot", "bread riots", "strike", "strike wave", "protest",
                        "protest movement", "massacre of protesters", "mutiny", "disturbance"}),
    ("Pogroms, witch-hunts", {"pogrom", "witch-hunt", "mage terror"}),
    ("Wars", {"war", "great war", "war of succession", "war of inheritance", "war of religion", "war of conquest",
              "war of alliance"}),
    ("Famines, crises", {"famine", "panic", "debt crisis", "dearth"}),
]


def _tint(hexcol, amount):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(c + (255 - c) * amount) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3, color=AXIS)
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=8)


def _smooth(x, k=10):
    x = np.asarray(x, float)
    if len(x) < k:
        return x
    pad = np.concatenate([np.full(k // 2, x[0]), x, np.full(k - k // 2 - 1, x[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")


# ============================================================== the figure
def figure(S, R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.gridspec import GridSpec

    sr = S.stats.series
    years = np.array(sr["year"])
    fig = plt.figure(figsize=(20, 12.6), dpi=110, facecolor=SURF)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.15, 0.85, 1.0], hspace=0.42, wspace=0.22,
                  left=0.065, right=0.985, top=0.93, bottom=0.06)
    y0, y1 = int(years[0]), int(years[-1])
    fig.text(0.065, 0.975, f"Arcanum v4 · seed {S.P['seed']} · {y0}–{y1}", fontsize=17, color=INK, weight="bold",
             va="top")
    alive = sum(s.alive for s in S.states)
    n_ep = sum(1 for e in R["episodes"] if e["family"] != "banditry")
    fig.text(0.065, 0.948, f"{sr['population'][0]:,} people became {sr['population'][-1]:,}; "
             f"{len(S.states)} realms existed, {alive} survive; {n_ep} political episodes and wars found "
             f"in hindsight; {len(S.inventions)} inventions.", fontsize=10.5, color=INK2, va="top")
    snaps = sorted(S.stats.snapshots)
    picks = [snaps[0], snaps[len(snaps) // 2], snaps[-1]] if len(snaps) >= 3 else snaps
    for j, yy in enumerate(picks):
        ax = fig.add_subplot(gs[0, j])
        political_map(S, ax, S.stats.snapshots[yy], f"Realms in {yy}", firms=(j == len(picks) - 1))
    ax = fig.add_subplot(gs[0, 3])
    density_map(S, ax, S.stats.snapshots[picks[-1]], f"Where people live, {picks[-1]}", ListedColormap(BLUE_RAMP))

    # ---- row 2: people
    ax = fig.add_subplot(gs[1, 0])
    _style(ax, "Population (thousands)")
    ax.plot(years, np.array(sr["population"]) / 1000, color=SLOTS[0], lw=2)
    _eras(ax, R)
    ax = fig.add_subplot(gs[1, 1])
    _style(ax, "Births and deaths per 1,000 people")
    pop = np.maximum(np.array(sr["population"], float), 1)
    cbr = _smooth(np.array(sr["births"]) / pop * 1000)
    cdr = _smooth(np.array(sr["deaths"]) / pop * 1000)
    ax.plot(years, cbr, color=SLOTS[0], lw=2)
    ax.plot(years, cdr, color=SLOTS[1], lw=2)
    ax.text(years[-1], cbr[-1], " births", color=INK2, fontsize=8, va="center")
    ax.text(years[-1], cdr[-1], " deaths", color=INK2, fontsize=8, va="center")
    ax.set_xlim(years[0], years[-1] + (years[-1] - years[0]) * 0.12)
    ax = fig.add_subplot(gs[1, 2])
    _style(ax, f"Real wage of a laborer (first decade = 100)")
    rw = _smooth(np.array(sr["real_wage"], float))
    ax.plot(years, rw / max(rw[:10].mean(), 1e-6) * 100, color=SLOTS[0], lw=2)
    _eras(ax, R)
    ax = fig.add_subplot(gs[1, 3])
    _style(ax, "Homicides per 100,000 (10-year average)")
    ax.plot(years, _smooth(sr["homicide_rate"]), color=SLOTS[0], lw=2)
    ax.set_ylim(bottom=0)
    _eras(ax, R)

    # ---- row 3: events, governments, inventions
    ax = fig.add_subplot(gs[2, 0:2])
    timeline(S, R, ax)
    ax = fig.add_subplot(gs[2, 2])
    _style(ax, "Realms by kind of government")
    stack = np.array([sr["gov_" + g] for g in GOV_DISPLAY], float)
    ax.stackplot(years, stack, colors=[GOV_COLOR[g] for g in GOV_DISPLAY], edgecolor=SURF, linewidth=0.6)
    used = [g for g in GOV_DISPLAY if stack[GOV_DISPLAY.index(g)].sum() > 0]
    from matplotlib.patches import Patch
    ax.legend([Patch(color=GOV_COLOR[g]) for g in used], used, fontsize=7.5, frameon=False, loc="upper left",
              ncol=2, labelcolor=INK2)
    ax.set_ylim(0, stack.sum(0).max() * 1.35 + 0.5)
    ax = fig.add_subplot(gs[2, 3])
    _style(ax, "Inventions per decade")
    inv = np.diff(np.array(sr["inventions"], float), prepend=0)
    dec = (years // 10) * 10
    dd = sorted(set(dec))
    vals = [inv[dec == d].sum() for d in dd]
    ax.bar(dd, vals, width=8, color=SLOTS[0], edgecolor=SURF, linewidth=0)
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def _eras(ax, R, labels=False):
    for i, er in enumerate(R["eras"]):
        if i % 2 == 1:
            ax.axvspan(er["start"], er["end"] + 1, color="#f4f4f4", zorder=0, lw=0)
        if labels and er["end"] - er["start"] >= 18:
            name = er["name"].replace("An Age of ", "")
            ax.text((er["start"] + er["end"]) / 2, 0.985, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color=INK2, style="italic")


def political_map(S, ax, snap, title, firms=False):
    w = S.world
    owner = snap["owner"]
    states = snap["states"]
    pm = w.prov_map
    img = np.ones((w.H, w.W, 3))
    land = w.terrain != SEA
    rgb = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    sea = rgb("#e9eef4")
    wild = rgb("#efece5")
    img[:] = sea
    cell_owner = np.where(pm >= 0, owner[np.clip(pm, 0, None)], -1)
    for x in range(w.W):
        pass
    fills = {}
    for si, (name, gov, color, alive) in enumerate(states):
        fills[si] = rgb(_tint(GOV_COLOR.get(gov, "#999999"), 0.42))
    o = cell_owner.T
    L = land.T
    img[L & (o < 0)] = wild
    for si, col in fills.items():
        img[L & (o == si)] = col
    ax.imshow(img, origin="lower", interpolation="nearest")
    # borders: provinces faint, realms dark
    pmT = pm.T
    for arr, col, lw in ((pmT, AXIS, 0.25), (o, INK, 0.9)):
        edges_h = (arr[:, 1:] != arr[:, :-1]) & L[:, 1:] & L[:, :-1]
        edges_v = (arr[1:, :] != arr[:-1, :]) & L[1:, :] & L[:-1, :]
        ys, xs = np.nonzero(edges_h)
        segs = [[(x + 0.5, y - 0.5), (x + 0.5, y + 0.5)] for y, x in zip(ys, xs)]
        ys, xs = np.nonzero(edges_v)
        segs += [[(x - 0.5, y + 0.5), (x + 0.5, y + 0.5)] for y, x in zip(ys, xs)]
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segs, colors=col, linewidths=lw))
    if firms and snap.get("firms"):
        fx = [c // w.H for c, s, m in snap["firms"]]
        fy = [c % w.H for c, s, m in snap["firms"]]
        ax.scatter(fx, fy, s=6, color=INK, linewidths=0, alpha=0.7, zorder=3)
    for si, (name, gov, color, alive) in enumerate(states):
        m = o == si
        if m.sum() < 6:
            continue
        yy, xx = np.nonzero(m)
        cx, cy = xx.mean(), yy.mean()
        # put the label on the realm's own land, nearest its centre
        k = np.argmin((xx - cx) ** 2 + (yy - cy) ** 2)
        t = ax.text(xx[k], yy[k], name, ha="center", va="center", fontsize=7.5, color=INK, weight="bold")
        import matplotlib.patheffects as pe
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def density_map(S, ax, snap, title, cmap):
    w = S.world
    pop = snap["pop"].astype(float)
    land = w.terrain != SEA
    img = np.where(land, np.log1p(pop), np.nan).T
    ax.set_facecolor("#e9eef4")
    im = ax.imshow(img, origin="lower", cmap=cmap, interpolation="nearest")
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
    ticks = [0, 1, 10, 50, 200]
    cb.set_ticks([np.log1p(t) for t in ticks if np.log1p(t) <= np.nanmax(img)])
    cb.set_ticklabels([str(t) for t in ticks if np.log1p(t) <= np.nanmax(img)])
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_visible(False)
    cb.set_label("people per cell", fontsize=7.5, color=INK2)


def timeline(S, R, ax):
    _style(ax, "What happened, found in hindsight (marker area ∝ deaths)")
    ax.grid(False)
    groups = [g for g, _ in LABEL_GROUPS]
    ypos = {g: len(groups) - 1 - i for i, g in enumerate(groups)}
    fam_color = {"political": SLOTS[0], "war": SLOTS[1], "economic": SLOTS[2]}
    items = [(e, e["family"]) for e in R["episodes"] if e["family"] != "banditry"]
    items += [(e, "economic") for e in R["economic"] if e["kind"] in ("famine", "panic", "debt crisis", "dearth")]
    for e, fam in items:
        lab = e.get("label", e.get("kind"))
        g = next((name for name, labs in LABEL_GROUPS if lab in labs), None)
        if g is None:
            continue
        y = ypos[g] + (np.random.default_rng(hash(str(e.get("name"))) % 2 ** 32).random() - 0.5) * 0.45
        x0, x1 = e["start_year"], e["end_year"]
        size = 8 + 5 * np.sqrt(max(e.get("deaths", 0), 0))
        if x1 > x0:
            ax.plot([x0, x1], [y, y], color=fam_color[fam], lw=1.2, alpha=0.6, solid_capstyle="round")
        ax.scatter([x0], [y], s=size, color=fam_color[fam], edgecolor=SURF, linewidth=0.8, alpha=0.85, zorder=3)
    # the most significant, named
    top = sorted([e for e in R["episodes"] if e["family"] not in ("banditry", "war")],
                 key=lambda e: -e["significance"])
    placed = []                     # (start, end, group) in years, to keep labels from colliding
    span = max(S.stats.series["year"][-1] - S.stats.series["year"][0], 1)
    per_char = span / 190.0         # roughly how many years one character of label text covers
    for e in top:
        g = next((name for name, labs in LABEL_GROUPS if e["label"] in labs), None)
        if g is None:
            continue
        text = e["name"].replace("the ", "", 1)
        a, b = e["start_year"], e["start_year"] + len(text) * per_char
        if any(g == gg and a < bb + 2 and b > aa - 2 for aa, bb, gg in placed):
            continue
        placed.append((a, b, g))
        ax.annotate(text, (e["start_year"], ypos[g]), xytext=(3, -12), textcoords="offset points",
                    fontsize=6.8, color=INK)
        if len(placed) >= 6:
            break
    ax.set_yticks([ypos[g] for g in groups])
    ax.set_yticklabels(groups, fontsize=8, color=INK2)
    ax.set_ylim(-0.7, len(groups) - 0.1)
    yrs = S.stats.series["year"]
    ax.set_xlim(yrs[0] - 2, yrs[-1] + 2)
    for g in groups:
        ax.axhline(ypos[g], color=GRID, lw=0.7, zorder=0)
    _eras(ax, R, labels=True)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", ls="", color=c) for c in fam_color.values()],
              ["uprisings and unrest", "wars between realms", "famines and crises"], fontsize=7.5, frameon=False,
              loc="lower left", ncol=3, labelcolor=INK2, bbox_to_anchor=(0, -0.2))


# ============================================================== the chronicle
def chronicle(S, R, path):
    L = []
    sr = S.stats.series
    y0, y1 = sr["year"][0], sr["year"][-1]
    w = S.world
    L.append(f"ARCANUM v5 · the history of seed {S.P['seed']}, {y0}–{y1}")
    L.append("=" * 72)
    L.append("Nothing below was scripted. The simulation only moved people, goods and money; the")
    L.append("episodes, their names and labels, the eras and the factions were all found afterwards by")
    L.append("reading the record (see arcanum5/analysis.py for the rules).")
    L.append("")
    L.append(f"THE WORLD IN {y0}: {w.n_prov} provinces, {sr['population'][0]:,} people, "
             f"{S.P['religions']} faiths.")
    first = [s for s in S.states if s.founded <= y0]
    for s in first:
        L.append(f"  {s.name:12s} {getattr(s, 'gov_start', s.gov)}")
    L.append("")
    L.append("ERAS (cut where the world's vital signs changed course)")
    for er in R["eras"]:
        lead = ", ".join(f"{'more' if v > 0 else 'less'} {dict(_ERA_WORDS).get(k, k)}"
                         for v, k in er["traits"][:3] if abs(v) > 0.4)
        L.append(f"  {er['start']}–{er['end']}  {er['name']}" + (f"  ({lead})" if lead else ""))
    L.append("")
    L.append("CHRONICLE")
    notes_by_year = defaultdict(list)
    # only the inventions that changed things most make the chronicle, at most one a year
    effects = np.array([float(np.max(i["effect"])) for i in S.inventions]) if S.inventions else np.zeros(1)
    big_inv = {i["item"] for i in S.inventions if float(np.max(i["effect"])) >= np.quantile(effects, 0.93)}
    inv_years = set()
    keep = NOTE_ORDER
    import re
    expelled = defaultdict(Counter)          # decade -> state name -> mages driven out
    seen_idea = set()
    for n in S.log.notes:
        k = n["kind"]
        if k == "expulsion":
            m = re.match(r"(.+) drives out (\d+) mages", n["text"])
            if m:
                expelled[n["year"] // 10 * 10][m.group(1)] += int(m.group(2))
                continue
        if k == "idea":
            key = (n["year"] // 10, n["text"])
            if key in seen_idea:
                continue
            seen_idea.add(key)
        if k in keep:
            notes_by_year[n["year"]].append((keep[k], n["text"]))
        elif k == "invention" and n.get("item") in big_inv and n["year"] not in inv_years:
            inv_years.add(n["year"])
            notes_by_year[n["year"]].append((60, n["text"]))
        elif k == "discovery" and "rich" in n["text"]:
            notes_by_year[n["year"]].append((70, n["text"]))
        elif k == "great death" and ("great mage" in n["text"]):
            pass
    eps = [e for e in R["episodes"] if e["family"] != "banditry"]
    ep_by_decade = defaultdict(list)
    for e in eps:
        ep_by_decade[e["start_year"] // 10 * 10].append(e)
    econ_by_decade = defaultdict(list)
    for e in R["economic"]:
        econ_by_decade[e["start_year"] // 10 * 10].append(e)
    bandits_by_decade = Counter(e["start_year"] // 10 * 10 for e in R["episodes"] if e["family"] == "banditry")
    for dec in range(y0 // 10 * 10, y1 + 1, 10):
        L.append("")
        era = next((er for er in R["eras"] if er["start"] <= dec + 5 <= er["end"] + 1), None)
        L.append(f"== the {dec}s" + (f"  ·  {era['name']}" if era else "") + " " + "=" * 20)
        for y in range(dec, dec + 10):
            lines = [t for _, t in sorted(notes_by_year.get(y, []), key=lambda x: x[0])]
            # cap a busy year: the affairs of crowns first, finds and fashions last
            for t in lines[:8]:
                L.append(f"  {y}  {t}")
            if len(lines) > 8:
                L.append(f"  {y}  ... and {len(lines) - 8} lesser events.")
        for name, k in expelled.get(dec, {}).items():
            L.append(f"  {dec}s {name} drove out {k} mage{'s' if k != 1 else ''} over the decade.")
        big = sorted(ep_by_decade.get(dec, []), key=lambda e: -e["significance"])
        shown = [e for e in big if e["significance"] >= 4.0][:6]
        rest = [e for e in big if e not in shown]
        if shown or rest or econ_by_decade.get(dec):
            L.append("   In hindsight:")
        for e in shown:
            L.append("   * " + describe(S, e))
        if rest:
            c = Counter(e["label"] for e in rest)
            L.append("   * also " + ", ".join(f"{n} {lab if n == 1 else _plural(lab)}" for lab, n in c.most_common()))
        econ = sorted(econ_by_decade.get(dec, []), key=lambda e: -e.get("deaths", 0))
        for e in econ[:3]:
            L.append("   * " + describe_econ(S, e))
        if len(econ) > 3:
            more = Counter(e["kind"] for e in econ[3:])
            L.append("   * and " + ", ".join(f"{n} smaller {k if n == 1 else _plural(k)}" for k, n in more.items()))
        if bandits_by_decade.get(dec):
            L.append(f"   * bandits plagued the roads ({bandits_by_decade[dec]} outbreaks of brigandage)")
    L.append("")
    L += fates(S)
    L += typology_text(R)
    L += factions_text(S, R)
    L += inventions_text(S)
    L += scorecard_text(R)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# which notes the chronicle keeps, and which come first in a crowded year
NOTE_ORDER = {k: i for i, k in enumerate([
    "government", "fall", "union", "independent", "secession", "collapse", "war", "peace", "succession",
    "schism", "accession", "regency", "rising", "charter", "plague", "reform", "feud", "execution", "default",
    "persecution", "pandemic", "drought", "marriage", "title", "extinct", "ennobled", "party", "estates", "rush", "idea",
    "mage policy", "insurgency", "warlord", "expulsion"])}

_ERA_WORDS = [("growth", "population growth"), ("wage", "prosperity"), ("violence", "political violence"),
              ("war", "war"), ("hunger", "hunger"), ("invention", "invention"), ("industry", "industry"),
              ("turnover", "regime change")]


def _plural(lab):
    if lab.endswith("y") and not lab.endswith("ey"):
        return lab[:-1] + "ies"
    if lab.endswith("s"):
        return lab
    if lab.endswith("ch"):
        return lab + "es"
    return lab + "s"


def describe(S, e):
    o = e["outcome"]
    bits = [f"{e['name'][0].upper() + e['name'][1:]} — {e['label']}"]
    facts = []
    if e["family"] == "war":
        nb = e['acts'].get('battle', 0)
        if e.get("cb") in ("crown", "county") and e.get("claimant", -1) >= 0:
            what = "the crown" if e["cb"] == "crown" else (S.world.prov_names[e["claim_provs"][0]] if e.get("claim_provs") else "a province")
            facts.append(f"fought for {S.name(e['claimant'])}'s claim to {what}" + (f" ({e['basis']})" if e.get("basis") else ""))
        facts.append(f"{nb} battle{'s' if nb != 1 else ''}, {e['deaths']:,} dead")
        if e.get("crown_won"):
            facts.append("the claimant took the throne")
        if o.get("provinces_changed"):
            win = o.get("winner", -1)
            facts.append(f"{o['provinces_changed']} provinces changed hands" +
                         (f", {S.states[win].name} the gainer" if win >= 0 else ""))
        else:
            facts.append("no lands changed hands")
        for s in o.get("state_ended", []):
            facts.append(f"{S.states[s].name} did not survive")
        return bits[0] + ": " + "; ".join(facts) + "."
    facts.append(f"{e['peak']:,} at its height" if e["peak"] else "")
    if e["deaths"]:
        facts.append(f"{e['deaths']:,} dead")
    if e["n_prov"] > 1:
        facts.append(f"across {e['n_prov']} provinces")
    if e["duration"] >= 1.5:
        facts.append(f"{e['duration']:.0f} years")
    if e["label"] in ("dynastic war", "barons' revolt", "peasant revolt") and e.get("why"):
        facts.append(e["why"])
    if e["elite_led"] and e["label"] in ("revolution", "failed revolution", "rebellion", "civil war"):
        facts.append("led by members of the elite")
    c = e["context"]
    if c.get("food_ratio", 1) >= 1.3:
        facts.append(f"bread at {c['food_ratio']:.1f}× its usual price")
    if c.get("default_before"):
        facts.append("after the treasury defaulted")
    if c.get("at_war"):
        facts.append("in wartime")
    res = []
    if o.get("gov_change"):
        g = o["gov_change"]
        res.append(f"{g[0]} gave way to {g[1]}")
    elif o.get("seized_by"):
        res.append("the rebels took power")
    if o.get("new_state") is not None:
        res.append(f"{S.states[o['new_state']].name} became independent")
    if o.get("concession"):
        res.append(f"followed by {o['concession']}")
    txt = bits[0] + ": " + "; ".join(f for f in facts if f)
    if res:
        txt += ". " + "; ".join(res)[0].upper() + "; ".join(res)[1:]
    return txt + "."


def describe_econ(S, e):
    k = e["kind"]
    if k == "famine":
        cause = ", ".join(e.get("cause", []))
        return f"{e['name'][0].upper() + e['name'][1:]}: {e['deaths']:,} starved in {len(e['provinces'])} " \
               f"province{'s' if len(e['provinces']) != 1 else ''} ({cause})."
    if k == "panic":
        return f"{e['name'][0].upper() + e['name'][1:]}: {e['closures']} firms failed in a year."
    if k == "debt crisis":
        return f"{e['name'][0].upper() + e['name'][1:]}: {', '.join(S.states[s].name for s in e['states'])} " \
               f"defaulted within three years of each other."
    if k == "dearth":
        return f"{e['name'][0].upper() + e['name'][1:]}: bread at {e['ratio']:.1f}× the price of recent years."
    return e["name"][0].upper() + e["name"][1:] + "."


def fates(S):
    L = ["THE REALMS"]
    for s in S.states:
        life = f"{s.founded}–{s.ended if s.ended >= 0 else 'today'}"
        how = getattr(s, "lineage", "") or ""
        L.append(f"  {s.name:12s} {life:12s} {s.gov if s.alive else 'fell (' + s.gov + ')':22s} {how}")
    L.append("")
    return L


def typology_text(R):
    T = R.get("typology")
    L = ["WHAT THE DATA SAY (clustering the episodes without their labels)"]
    if not T:
        L += ["  Too few episodes to cluster.", ""]
        return L
    L.append(f"  {T['n']} episodes of unrest fall into {T['k']} natural groups (silhouette {T['silhouette']:.2f}).")
    L.append(f"  Agreement with the rule-based labels (adjusted Rand index): {T['ari']:.2f}  "
             f"(1 = the same partition, 0 = unrelated).")
    for c in T["clusters"]:
        labs = ", ".join(f"{n} {l}" for l, n in c["labels"])
        L.append(f"  - group of {c['size']}: {'; '.join(c['traits']) or 'ordinary'}  →  {labs}")
        L.append(f"      e.g. {c['example']}")
    L.append("")
    return L


def factions_text(S, R):
    from . import names
    L = ["FACTIONS AT THE END (communities in the web of patrons, clients and kin)"]
    for si, f in R.get("factions", {}).items():
        st = S.states[si]
        L.append(f"  {st.name}: {f['n']} notables, modularity {f['modularity']:.2f}")
        for d in f["factions"][:3]:
            occ = " and ".join(o for o, _ in d["occupations"])
            house = names.house_name(S.P["seed"], d["house"])
            L.append(f"    - {d['size']} around {S.name(d['leader'])} ({occ}; "
                     f"{d['house_share']:.0%} of house {house}; {IDEOLOGIES[d['ideology']]})")
    L.append("")
    return L


def inventions_text(S):
    L = ["THE GREAT INVENTIONS (largest effects)"]
    inv = sorted(S.inventions, key=lambda i: -float(np.max(i["effect"])))[:12]
    for i in inv:
        who = S.name(i["inventor"])
        L.append(f"  {i['first_year']}  the {i['name']} ({i['parts'][0]} + {i['parts'][1]}), "
                 f"by {who} of {S.states[i['first_state']].name}; mainly {i['lead'].replace('_', ' ')}")
    if getattr(S, "multiple_discoveries", None):
        L.append(f"  {len(S.multiple_discoveries)} inventions were made twice, independently.")
    L.append("")
    return L


def scorecard_text(R):
    L = ["SCORECARD: does this history behave like real history?"]
    ok = sum(c["ok"] for c in R["scorecard"])
    L.append(f"  {ok} of {len(R['scorecard'])} regularities reproduced.")
    for c in R["scorecard"]:
        L.append(f"  [{'x' if c['ok'] else ' '}] {c['name']}: {c['finding']}.")
        L.append(f"        here: {c['value']}   ({c['source']})")
    L.append("")
    return L


# ============================================================== tables
def episodes_csv(S, R, path):
    cols = ["id", "name", "label", "family", "start_year", "end_year", "duration", "peak", "deaths", "n_prov",
            "realm", "movement_goals", "ideologies", "elite_led", "outcome", "food_ratio", "at_war",
            "default_before", "cluster", "significance"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for e in R["episodes"]:
            o = e["outcome"]
            out = "; ".join(f"{k}={v}" for k, v in o.items() if v)
            c = e.get("context", {})
            wr.writerow([e["id"], e["name"], e["label"], e["family"], e["start_year"], e["end_year"],
                         round(e["duration"], 2), e["peak"], e["deaths"], e["n_prov"],
                         S.states[e["state"]].name if e["state"] >= 0 else "", "|".join(e["goals"]),
                         "|".join(e["ideologies"]), e["elite_led"], out, round(c.get("food_ratio", 1.0), 2),
                         c.get("at_war", ""), c.get("default_before", ""), e.get("cluster", ""),
                         round(e["significance"], 2)])
