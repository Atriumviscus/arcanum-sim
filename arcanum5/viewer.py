"""The viewer: a self-contained web page that replays a run.

    from arcanum4 import viewer
    viewer.write(S, R, "arcanum_v4_seed7_viewer.html")       # open it in any browser

Everything the page shows is packed into one JSON document here, year by year: who owned each
province, how many lived there, what bread cost, how far the state reached, how restless people
were, where the mills and the mages were; every act of the record with the episode it belongs to;
every episode with its running label while it lasted, the forecast history made of it, and its
final label in hindsight; the eras, realms, rulers, chronicle lines and yearly series.

The page itself is `viewer.html` next to this file: plain HTML, CSS and JavaScript, no libraries,
works offline. `write_data` writes just the JSON, for other front ends."""

import json
import os
from collections import defaultdict

import numpy as np

from .config import IDEOLOGIES
from .eventlog import ACT_KINDS, AK
from .report import LABEL_GROUPS, describe, describe_econ

GOV_LIST = ["Monarchy", "Council", "Theocracy", "Junta", "Warlord", "Commune", "Mage-ruled"]
GROUPS = [g for g, _ in LABEL_GROUPS] + ["Brigandage"]
# chronicle lines worth showing as they happen (inventions, finds and ideas are filtered below)
NOTE_KINDS = {"government", "war", "peace", "secession", "fall", "reform", "rising", "warlord", "collapse",
              "default", "rush", "pandemic", "drought", "persecution", "party", "execution", "independent",
              "mage policy", "insurgency", "accession", "spell", "expulsion", "idea",
              "succession", "regency", "union", "charter", "feud", "marriage", "title", "extinct", "estates",
              "schism", "plague"}


def _group(label):
    for i, (_, labs) in enumerate(LABEL_GROUPS):
        if label in labs:
            return i
    return len(LABEL_GROUPS)        # brigandage and insurgency


def _slots(S, owner_frames):
    """Give each realm one of eight map colours for its whole life, unlike its neighbours' when it
    first appears (a colour follows the realm, never its rank)."""
    w = S.world
    slot = {}
    for frame in owner_frames:
        present = set(int(o) for o in frame if o >= 0)
        for r in sorted(present - set(slot)):
            nb = set()
            for p in np.flatnonzero(frame == r):
                for q in w.prov_adj[p]:
                    o = int(frame[q])
                    if o >= 0 and o != r and o in slot:
                        nb.add(slot[o])
            used = [sum(1 for o in present if slot.get(o) == k) for k in range(8)]
            pool = [k for k in range(8) if k not in nb] or list(range(8))
            slot[r] = min(pool, key=lambda k: (used[k], k))
    return slot


def _r(v, nd=1):
    return round(float(v), nd)


def build(S, R):
    """The run as a list of (name, value) sections, all plain JSON types."""
    w = S.world
    sr = S.stats.series
    years = [int(y) for y in sr["year"]]
    y0 = years[0]
    fr = S.stats.frames
    owner = [np.asarray(a) for a in fr["owner"]]
    slot = _slots(S, owner)

    # ---- realms: who they were, how they came and went, their rulers and governments
    rulers, govs = defaultdict(list), defaultdict(list)
    for c in S.log.changes:
        if c["kind"] == "ruler" and c.get("ruler", -1) is not None and c.get("ruler", -1) >= 0:
            rulers[c["state"]].append([int(c["year"]), S.name(int(c["ruler"])), str(c.get("reason", ""))])
        elif c["kind"] == "government" and c.get("old") != c.get("new"):
            govs[c["state"]].append([int(c["year"]), str(c["new"]), str(c.get("reason", ""))])
    realms = [dict(id=i, name=st.name, founded=int(st.founded), ended=int(st.ended), slot=int(slot.get(i, i % 8)),
                   lineage=str(getattr(st, "lineage", "") or ""), gov0=str(getattr(st, "gov_start", st.gov)),
                   govs=govs.get(i, []), rulers=rulers.get(i, []), title=str(getattr(st, "ruler_title", "") or ""))
              for i, st in enumerate(S.states)]
    ry = defaultdict(list)
    for row in S.stats.state_rows:
        ry[int(row["year"])].append([
            int(row["state"]), GOV_LIST.index(row["gov"]) if row["gov"] in GOV_LIST else 0, int(row["pop"]),
            int(row["provinces"]), int(row["soldiers"]), _r(row["revenue"]), _r(row["debt"]),
            int(round(100 * float(row["legitimacy"]))), int(row.get("capital", -1)),
            S.name(int(row["ruler"])) if row["ruler"] is not None and row["ruler"] >= 0 else "",
            list(row.get("wars", [])), int(round(100 * float(row["control"]))), int(row.get("mage_policy", 0)),
            int(bool(row.get("serfdom", False))), int(row.get("persecutes", -1)), _r(row.get("industry", 1.0), 2)])
    realm_years = [ry.get(y, []) for y in years]

    # ---- bands: rebel armies, parties, gangs (the ones that held land or fought for power)
    bands = {}
    for b in S.bands:
        if b.goal == "loot" and b.peak < 30:
            continue
        bands[int(b.id)] = dict(name=b.name, goal=b.goal, ideology=b.ideology, peak=int(b.peak),
                                founded=int(b.founded), ended=int(b.ended), claim=str(getattr(b, "claim", "") or ""),
                                leader=S.name(int(b.leader)) if b.leader >= 0 else "")

    # ---- the record: acts with their episode, episodes with their labels
    A = S.log.acts_array()
    ep_of = np.full(len(A), -1)
    episodes = []
    for e in R["episodes"]:
        for m in e.get("members", []):
            ep_of[m] = e["id"]
        o = e["outcome"]
        episodes.append(dict(
            id=e["id"], name=e["name"], label=e["label"], group=_group(e["label"]), family=e["family"],
            y0=e["start_year"], y1=e["end_year"], t0=int(e["start"]), t1=int(e["end"]), deaths=int(e["deaths"]),
            peak=int(e["peak"]), provs=[int(p) for p in e["provinces"]], states=[int(s) for s in e["states"]],
            state=int(e.get("state", -1) if e.get("state") is not None else -1),
            why=e.get("why", ""), elite=bool(e["elite_led"]), cluster=int(e.get("cluster", -1)),
            sig=_r(e["significance"], 2), x=_r(e["x"]), y=_r(e["y"]), text=describe(S, e),
            acts=dict(e["acts"]), bands=[int(b) for b in e.get("movements", [])],
            gov=list(o["gov_change"][:2]) if o.get("gov_change") else None,
            running=e.get("running", []), forecast=e.get("forecast", [])))
    keep = A["kind"] != AK["homicides"] if len(A) else np.zeros(0, bool)
    acts = [[int(a["tick"]), int(a["x"]), int(a["y"]), int(a["kind"]), int(a["n"]), int(a["deaths"]), int(ep_of[i])]
            for i, a in enumerate(A) if keep[i]]
    econ = [dict(name=e.get("name", e["kind"]), kind=e["kind"], y0=int(e["start_year"]), y1=int(e["end_year"]),
                 deaths=int(e.get("deaths", 0) or 0),
                 provs=[int(p) for p in e.get("provinces", []) if p is not None and p >= 0],
                 text=describe_econ(S, e)) for e in R["economic"]]

    # ---- chronicle lines as they happened: the great inventions, the rich finds, one line per idea
    inv = [i for i in S.inventions]
    cut = float(np.quantile([float(np.max(i["effect"])) for i in inv], 0.93)) if inv else 0
    big = {i["item"] for i in inv if float(np.max(i["effect"])) >= cut}
    notes, seen = [], set()
    for n in S.log.notes:
        k = n["kind"]
        ok = (k in NOTE_KINDS) or (k == "invention" and n.get("item") in big) or \
             (k == "discovery" and "rich" in n["text"])
        if k in ("idea", "expulsion"):
            key = (k, n["text"][:40], n["year"] // 10)
            ok = ok and key not in seen
            seen.add(key)
        if ok:
            notes.append([int(n["year"]), k, n["text"]])

    # ---- the map: terrain, provinces, rivers, hidden wealth and the academies
    deposits = [[int(w.dep_cell[d]), int(w.dep_kind[d]), int(w.dep_found_year[d]), int(bool(w.dep_rich[d]))]
                for d in range(len(w.dep_cell))]
    academies = [[int(a.cell), a.name, int(a.founded)] for a in S.academies]
    keep_series = ["population", "births", "deaths", "real_wage", "food_price", "cpi", "homicide_rate",
                   "life_expectancy", "infant_mortality", "tfr", "literacy", "gini_wealth", "famine_deaths",
                   "inventions", "firms", "farm_share", "states", "food_price_dispersion", "emigrants",
                   "mean_control", "n_mage", "n_soldier", "n_bandit", "urban_share"]
    series = {k: [round(float(v), 4) for v in sr[k]] for k in keep_series if k in sr}
    series["year"] = years
    frames = {}
    for k, v in fr.items():
        if k == "trade":
            frames[k] = [list(x) for x in v]
        else:
            frames[k] = [np.asarray(a).astype(int).tolist() for a in v]
    T = R.get("typology") or {}
    fore = R.get("foresight") or {}
    top = max(R["episodes"], key=lambda e: e["significance"]) if R["episodes"] else None
    meta = dict(seed=int(S.P["seed"]), start=y0, end=years[-1], tpy=int(S.TPY), W=int(w.W), H=int(w.H),
                provinces=int(w.n_prov), people0=int(sr["population"][0]), people1=int(sr["population"][-1]),
                kinds=ACT_KINDS, govs=GOV_LIST, groups=GROUPS, religions=list(S.religion_names),
                ideologies=list(IDEOLOGIES),
                resources=["iron", "coal", "gold"], terrain=["sea", "plains", "forest", "hills", "mountains", "desert"],
                top=top["name"] if top else "", label_groups=[[g, sorted(labs)] for g, labs in LABEL_GROUPS])
    return [
        ("meta", meta),
        ("map", dict(terrain=w.terrain.ravel().astype(int).tolist(), prov=w.prov_map.ravel().astype(int).tolist(),
                     river=w.river.ravel().astype(int).tolist(), names=list(w.prov_names),
                     capital=[int(c) for c in w.prov_capital],
                     adj=[sorted(int(q) for q in w.prov_adj[p]) for p in range(w.n_prov)],
                     deposits=deposits, academies=academies)),
        ("realms", realms),
        ("realmYears", realm_years),
        ("bands", bands),
        ("frames", frames),
        ("series", series),
        ("eras", [dict(y0=int(e["start"]), y1=int(e["end"]), name=e["name"],
                       traits=[[_r(v, 2), str(k)] for v, k in e["traits"][:4]]) for e in R["eras"]]),
        ("episodes", episodes),
        ("econ", econ),
        ("acts", acts),
        ("notes", notes),
        ("typology", dict(k=T.get("k"), ari=T.get("ari"), silhouette=T.get("silhouette"), n=T.get("n"),
                          clusters=[dict(id=c["id"], size=c["size"], traits=list(c["traits"]), example=c.get("example", ""),
                                         labels=[[str(l), int(n)] for l, n in c["labels"]])
                                    for c in T.get("clusters", [])])),
        ("foresight", fore),
        ("scorecard", [dict(name=c["name"], finding=c["finding"], value=str(c["value"]), ok=bool(c["ok"]),
                            source=c["source"]) for c in R["scorecard"]]),
    ]


def to_json(sections):
    """One section per line inside a JSON array, so a person (or Claude) can read or diff it."""
    lines = [json.dumps({"k": k, "v": v}, separators=(",", ":"), ensure_ascii=False) for k, v in sections]
    return "[\n" + ",\n".join(lines) + "\n]\n"


TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.html")
SLOT = '<script id="world-data" type="application/json"></script>'


def write(S, R, path, open_browser=False):
    """Write the viewer as one HTML file with the run's data inside it (works offline)."""
    with open(TEMPLATE, encoding="utf-8") as f:
        page = f.read()
    data = to_json(build(S, R)).replace("</", "<\\/")
    if SLOT not in page:
        raise ValueError("viewer.html has no data slot")
    page = page.replace(SLOT, SLOT.replace("></script>", ">" + data + "</script>"), 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    if open_browser:
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(path))
    return path


def write_data(S, R, path):
    """Just the data, for another front end."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_json(build(S, R)))
    return path
