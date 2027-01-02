"""Hindsight: finding out what happened, after the fact, from the raw record.

The simulation never decides that "a revolution happens". It only logs small acts (a crowd in a
cell, a volley, a battle, a raid) and institutional changes (a new ruler, a new government).
This module reads that record the way a historian would:

1. Episodes.  Acts close together in space and time, or carried out by the same movement, are
   joined into one episode (a graph: acts are nodes, nearness and shared organization are edges,
   episodes are its connected components). Interstate wars are built from declarations, battles
   and peace treaties.
2. Labels.  Each episode is described by features (size, deaths, duration, spread, organization,
   leadership, what changed afterwards, whether bread was dear) and labelled by explicit rules
   built from Aaron's definitions:
       riot        a mass outpouring of violent rage
       rebellion   a rejection of the ruling authority
       revolution  a rejection of a system, usually led by a vanguard of other elites
3. Types.  Separately, the same features are clustered without any labels (k-means). If the
   clusters line up with the rule labels, the definitions carve history at its joints; if not,
   the data are telling us about a kind of event we have no word for yet.
4. Economic episodes.  Famines (and whether grain was leaving the starving provinces, as in
   Ireland 1845-52), dear years, waves of bankruptcy, sovereign-debt crises.
5. Eras.  The key yearly series are cut into periods where they behave differently (change-point
   segmentation), and each era gets a name from what set it apart.
6. Factions.  The web of patrons, clients and kin among the notables is split into communities.
7. Scorecard.  Regularities historians and social scientists have found in real history, checked
   against the simulated one."""

from collections import Counter, defaultdict

import numpy as np

from .config import GOV_ORDER, OCC
from .eventlog import ACT_KINDS, AK

CROWD = {"protest", "riot", "strike", "repression", "pogrom", "lynching", "massacre", "mutiny", "mage_attack"}
ARMED = {"uprising", "seizure", "coup", "battle", "siege"}
BANDIT = {"raid", "skirmish"}
POLITICAL_GOALS = {"seize", "revolution", "secede", "mage_coup", "warlord", "redress", "privileges"}
OCC_NAME = {v: k for k, v in OCC.items()}


# ============================================================== small helpers
def _year(S, tick):
    return S.P["start_year"] + int(tick) // S.TPY


def _org(S, oid):
    if oid is None or oid < 0 or oid >= len(S.orgs):
        return None
    return S.orgs[oid]


def _pname(S, p):
    return S.world.prov_names[int(p)] if p >= 0 else "the wilds"


def _sname(S, si):
    return S.states[si].name if 0 <= si < len(S.states) else "no realm"


def _years(a, b):
    return f"{a}" if a == b else f"{a}–{b}"


def _mode(values, default=-1):
    c = Counter(v for v in values if v is not None and v >= 0)
    return c.most_common(1)[0][0] if c else default


# ============================================================== 1. episodes
def build_episodes(S, t_scale=6.0, s_scale=7.0):
    """Join acts into episodes. Two acts are linked when they are within ~6 seasons and ~7 cells
    of each other (scaled distance < 1), or when the same political movement carried both out
    less than five years apart. Bandit raids are linked among themselves only."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    A = S.log.acts_array()
    if len(A) == 0:
        return []
    kinds = np.array([ACT_KINDS[k] for k in A["kind"]])
    org_kind = np.array([(_org(S, o).kind if _org(S, o) is not None else "") for o in A["org"]])
    is_war = np.isin(kinds, ["battle", "siege"]) & (org_kind == "state")
    fam = np.where(np.isin(kinds, list(BANDIT)), "banditry", "political")
    keep = ~is_war & (kinds != "homicides")
    idx = np.flatnonzero(keep)
    episodes = []
    for family in ("political", "banditry"):
        sel = idx[fam[idx] == family]
        if len(sel) == 0:
            continue
        pts = np.column_stack([A["tick"][sel] / t_scale, A["x"][sel] / s_scale, A["y"][sel] / s_scale])
        tree = cKDTree(pts)
        pairs = tree.query_pairs(1.0, output_type="ndarray")
        rows, cols = [pairs[:, 0]], [pairs[:, 1]]
        # the same movement links its own acts through time, wherever they happen
        if family == "political":
            orgs = A["org"][sel]
            by_org = defaultdict(list)
            for j, o in enumerate(orgs):
                ob = _org(S, int(o))
                if ob is not None and ob.kind == "band" and getattr(ob, "goal", "") in POLITICAL_GOALS:
                    by_org[int(o)].append(j)
            for o, js in by_org.items():
                js = sorted(js, key=lambda j: A["tick"][sel][j])
                for a, b in zip(js[:-1], js[1:]):
                    if A["tick"][sel][b] - A["tick"][sel][a] <= 20:
                        rows.append(np.array([a]))
                        cols.append(np.array([b]))
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        n = len(sel)
        G = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
        ncomp, lab = connected_components(G, directed=False)
        for comp in range(ncomp):
            for members in _split_lulls(A, sel[lab == comp]):
                episodes.append(_describe(S, A, kinds, members, family))
    episodes += build_wars(S, A, kinds, is_war)
    episodes.sort(key=lambda e: (e["start"], -e["deaths"]))
    for i, e in enumerate(episodes):
        e["id"] = i
    return episodes


def _split_lulls(A, members, gap=8, max_years=20, tpy=4):
    """A chain of acts that goes quiet for two years is two episodes, not one; a very long chain
    is cut at its quieter moments until each piece is at most ~20 years."""
    order = members[np.argsort(A["tick"][members], kind="stable")]
    t = A["tick"][order]
    pieces = [order]
    for g in (gap, gap // 2, 2):
        out = []
        for piece in pieces:
            tt = A["tick"][piece]
            if g != gap and tt[-1] - tt[0] <= max_years * tpy:
                out.append(piece)
                continue
            cut = np.flatnonzero(np.diff(tt) > g) + 1
            out.extend(np.split(piece, cut))
        pieces = out
    # a struggle that never pauses is still cut into phases of at most ~20 years, at its quietest
    # season (as historians split the Thirty Years' War into its Bohemian, Danish and Swedish phases)
    pieces = [q for p in pieces if len(p) for q in _split_long(A, p, max_years * tpy)]
    return [p for p in pieces if len(p)]


def _split_long(A, piece, max_ticks):
    tt = A["tick"][piece]
    if len(piece) < 2 or tt[-1] - tt[0] <= max_ticks:
        return [piece]
    lo, hi = tt[0] + max_ticks // 4, tt[-1] - max_ticks // 4
    d = np.diff(tt)
    inner = np.flatnonzero((tt[:-1] >= lo) & (tt[1:] <= hi))
    if len(inner) == 0:
        inner = np.arange(len(d))
    j = int(inner[np.argmax(d[inner])])
    if d[j] <= 1:                                   # it never paused: cut at its least active season
        ticks, counts = np.unique(tt, return_counts=True)
        mid = (ticks >= lo) & (ticks <= hi)
        if mid.any():
            quiet = ticks[mid][np.argmin(counts[mid])]
            j = int(np.searchsorted(tt, quiet, side="right") - 1)
    j = min(max(j, 0), len(piece) - 2)
    return _split_long(A, piece[:j + 1], max_ticks) + _split_long(A, piece[j + 1:], max_ticks)


def _describe(S, A, kinds, members, family, horizon=None, context=None):
    """Features of one episode, read off its acts and off what changed around it. With a horizon,
    only what had happened by that tick counts (the episode as it looked while under way)."""
    ticks = A["tick"][members]
    t0, t1 = int(ticks.min()), int(ticks.max())
    ks = Counter(kinds[members])
    n = A["n"][members]
    per_tick = defaultdict(int)
    for t, k in zip(ticks, n):
        per_tick[int(t)] += int(k)
    provs = sorted(set(int(p) for p in A["prov"][members]))
    states = [int(s) for s in A["state"][members]]
    main = _mode(states)
    org_ids = sorted(set(int(o) for o in A["org"][members] if o >= 0))
    bands = [S.orgs[o] for o in org_ids if S.orgs[o].kind == "band"]
    movements = [b for b in bands if getattr(b, "goal", "") in POLITICAL_GOALS]
    e = dict(family=family, start=t0, end=t1, start_year=_year(S, t0), end_year=_year(S, t1),
             duration=(t1 - t0 + 1) / S.TPY, acts=dict(ks), n_acts=int(len(members)),
             peak=int(max(per_tick.values())), volume=int(n.sum()), deaths=int(A["deaths"][members].sum()),
             provinces=provs, n_prov=len(provs), states=sorted(set(s for s in states if s >= 0)), state=main,
             orgs=org_ids, movements=[b.id for b in movements],
             goals=sorted(set(b.goal for b in movements)), ideologies=sorted(set(b.ideology for b in movements
                                                                                   if b.ideology != "none")),
             elite_led=any(getattr(b, "leader_notable", False) or getattr(b, "leader_edu", 0) >= 8
                           or getattr(b, "leader_occ", -1) in (OCC["landlord"], OCC["owner"], OCC["official"],
                                                               OCC["scholar"], OCC["technologist"], OCC["mage"])
                           for b in movements),
             mage_led=any(getattr(b, "leader_mage", False) or b.goal == "mage_coup" for b in movements),
             leaders=[b.leader for b in movements if b.leader >= 0],
             x=float(A["x"][members].mean()), y=float(A["y"][members].mean()), members=[int(m) for m in members])
    e["outcome"] = _outcomes(S, e, horizon)
    e["context"] = _context(S, e) if context is None else context
    return e


def build_wars(S, A, kinds, is_war):
    """Wars between realms: from the declaration to the peace, with the battles fought between."""
    wars = []
    open_w = {}
    for c in S.log.changes:
        if c["kind"] == "war":
            key = tuple(sorted((c["state"], c["enemy"])))
            if key not in open_w:
                open_w[key] = dict(start=c["tick"], attacker=c["state"], defender=c["enemy"],
                                   cb=c.get("cb") or "conquest", claimant=c.get("claimant", -1),
                                   claim_provs=list(c.get("provs", [])), basis=c.get("basis", ""), of=c.get("of", -1))
        elif c["kind"] == "peace":
            key = tuple(sorted((c["state"], c["enemy"])))
            w = open_w.pop(key, None)
            if w is None:
                continue
            w["end"] = c["tick"]
            w["crown"] = bool(c.get("crown", False))
            w["gains"] = {c["state"]: list(c.get("gained_a", [])), c["enemy"]: list(c.get("gained_b", []))}
            wars.append(w)
    last = S.tick
    for key, w in open_w.items():
        # a war nobody ended by treaty ends when one of the two realms does
        ends = [(S.states[s].ended - S.P["start_year"] + 1) * S.TPY - 1 for s in key if S.states[s].ended >= 0]
        w["end"] = max(w["start"], min([last] + ends))
        w["gains"] = {}
        w["ongoing"] = not ends
        wars.append(w)
    war_idx = np.flatnonzero(is_war)
    war_org = A["org"][war_idx]
    war_state_of_org = {s.id: i for i, s in enumerate(S.states)}
    out = []
    for w in wars:
        a, b = w["attacker"], w["defender"]
        ids = {S.states[a].id, S.states[b].id}
        sel = war_idx[(A["tick"][war_idx] >= w["start"]) & (A["tick"][war_idx] <= w["end"] + 1)
                      & np.isin(war_org, list(ids))]
        ks = Counter(kinds[sel])
        deaths = int(A["deaths"][sel].sum())
        provs = sorted(set(int(p) for p in A["prov"][sel]))
        gains = w.get("gains", {})
        ga, gb = len(gains.get(a, [])), len(gains.get(b, []))
        e = dict(family="war", start=int(w["start"]), end=int(w["end"]), start_year=_year(S, w["start"]),
                 end_year=_year(S, w["end"]), duration=(w["end"] - w["start"] + 1) / S.TPY, acts=dict(ks),
                 n_acts=int(len(sel)), peak=int(A["n"][sel].max()) if len(sel) else 0,
                 volume=int(A["n"][sel].sum()), deaths=deaths, provinces=provs, n_prov=len(provs),
                 states=[a, b], state=a, attacker=a, defender=b, orgs=[], movements=[], goals=[], ideologies=[],
                 elite_led=True, mage_led=False, leaders=[], gains=gains, ongoing=w.get("ongoing", False),
                 cb=w.get("cb", "conquest"), claimant=int(w.get("claimant", -1) if w.get("claimant") is not None else -1),
                 claim_provs=[int(p) for p in w.get("claim_provs", [])], basis=str(w.get("basis", "") or ""),
                 ally_of=int(w.get("of", -1) if w.get("of") is not None else -1), crown_won=bool(w.get("crown", False)),
                 x=float(A["x"][sel].mean()) if len(sel) else 0.0, y=float(A["y"][sel].mean()) if len(sel) else 0.0,
                 members=[int(m) for m in sel])
        e["outcome"] = dict(winner=a if ga > gb else b if gb > ga else -1, provinces_changed=ga + gb,
                            state_ended=[s for s in (a, b) if S.states[s].ended >= 0
                                         and S.states[s].ended <= e["end_year"] + 1])
        e["context"] = {}
        out.append(e)
    return out


def _changes_between(S, lo, hi):
    """The institutional changes logged between two ticks (the log is in time order)."""
    ch = S.log.changes
    if getattr(S, "_change_ticks_n", -1) != len(ch):
        S._change_ticks = np.array([c["tick"] for c in ch], int)
        S._change_ticks_n = len(ch)
    a, b = np.searchsorted(S._change_ticks, [lo, hi], side="left")[0], \
        np.searchsorted(S._change_ticks, hi, side="right")
    return ch[a:b]


def _outcomes(S, e, horizon=None):
    """What changed in the episode's realms from its start to two years after its end (or, for an
    episode still under way, up to the moment it is looked at)."""
    lo, hi = e["start"] - 1, (e["end"] + 2 * S.TPY if horizon is None else horizon)
    sts = set(e["states"])
    mv = set(e["movements"])
    out = dict(gov_change=None, ruler_change=None, seized_by=None, new_state=None, concession=None,
               collapse=False, coup=False)
    for c in _changes_between(S, lo, hi):
        if c["state"] not in sts and c.get("parent", -9) not in sts:
            continue
        k = c["kind"]
        if k == "government" and c["old"] != c["new"] and out["gov_change"] is None:
            out["gov_change"] = (c["old"], c["new"], c.get("reason", ""), c.get("ideology"))
            out["gov_tick"] = (c["tick"], c["state"])
        elif k == "seizure" and (c.get("band") in mv or not mv):
            out["seized_by"] = (c.get("band"), c.get("goal"), c.get("ideology"))
        elif k == "ruler" and not c.get("orderly", c.get("reason") in ("succession", "start")):
            out["ruler_change"] = c.get("reason")
        elif k == "new_state" and (c.get("band") in mv or not mv):
            out["new_state"] = c["state"]
        elif k == "concession" or (k == "policy" and "crown authority" not in str(c.get("policy"))):
            out["concession"] = c.get("policy")
        elif k == "charter":
            out["concession"] = "a charter of liberties"
        elif k in ("collapse", "end"):
            out["collapse"] = True
        elif k == "coup":
            out["coup"] = True
    return out


def _context(S, e):
    """Was bread dear? Were people starving? Was the realm at war or broke?"""
    y = e["start_year"]
    rows = S._prov_year
    provs = e["provinces"]
    ctx = dict(food_ratio=1.0, famine=0.0, at_war=False, default_before=False)
    if rows is not None and len(provs):
        m_now = (rows["y"] == y) & np.isin(rows["p"], provs)
        m_before = (rows["y"] >= y - 10) & (rows["y"] < y) & np.isin(rows["p"], provs)
        if m_now.any() and m_before.any():
            ctx["food_ratio"] = float(rows["food"][m_now].mean() / max(np.median(rows["food"][m_before]), 1e-6))
        if m_now.any():
            pop = max(rows["pop"][m_now].sum(), 1)
            ctx["famine"] = float(rows["famine"][m_now].sum() / pop)
    sts = set(e["states"])
    for c in S.log.changes:
        if c["kind"] == "war" and c["state"] in sts | {c.get("enemy")} and c["tick"] <= e["start"]:
            # at war if a war begun before the start had not yet ended
            ctx["at_war"] = ctx["at_war"] or _war_open_at(S, c, e["start"])
        if c["kind"] == "default" and c["state"] in sts and e["start"] - 12 * S.TPY <= c["tick"] <= e["start"]:
            ctx["default_before"] = True
    return ctx


def _war_open_at(S, c, tick):
    key = {c["state"], c["enemy"]}
    for d in S.log.changes:
        if d["kind"] == "peace" and {d["state"], d["enemy"]} == key and c["tick"] <= d["tick"]:
            return d["tick"] >= tick
    return True


# ============================================================== 2. labels
def classify(S, e):
    """Explicit rules, in order of precedence. Returns (label, short reason)."""
    if e["family"] == "war":
        big = e["deaths"] >= max(50, 0.004 * _pop_at(S, e["start_year"]))
        e["great"] = bool(big)
        cb = e.get("cb", "conquest")
        if cb == "crown":
            return "war of succession", "one realm fought to put its claimant on another's throne"
        if cb == "county":
            return "war of inheritance", "a ruler pressed a claim to a province by right of blood or treaty"
        if cb == "holy":
            return "war of religion", "a war declared for the faith"
        if cb == "ally":
            return "war of alliance", "a realm came to the aid of its kin by marriage"
        return ("great war" if big else "war of conquest"), "a war for land, without a claim"
    acts = e["acts"]
    o = e["outcome"]
    ctx = e["context"]
    n = max(e["n_acts"], 1)
    goals = set(e["goals"])
    share = lambda *ks: sum(acts.get(k, 0) for k in ks) / n
    deaths = e["deaths"]
    if e["family"] == "banditry":
        if e["duration"] >= 5 and acts.get("skirmish", 0) >= 3:
            return "insurgency", "years of raiding and running fights with the garrisons"
        return "brigandage", "bandits on the roads"
    quick = e["duration"] <= 2.5 or e["n_prov"] <= 2        # coups are sudden and central
    if (acts.get("coup") or o["coup"] or "mage_coup" in goals) and quick:
        if "mage_coup" in goals or e["mage_led"]:
            return "mage coup", "mages took power by force at the capital"
        return "coup", "soldiers or grandees seized power at the capital"
    if "mage_coup" in goals:
        goals = (goals - {"mage_coup"}) | {"seize"}           # a long mage war is a civil war, not a coup
    gov = o["gov_change"]
    if "revolution" in goals or (gov and o["seized_by"] and o["seized_by"][1] == "revolution"):
        trad = set(e["ideologies"]) == {"traditionalist"}
        if gov and (o["seized_by"] or "revolution" in (gov[2] or "") or "restoration" in (gov[2] or "")):
            if trad:
                return "restoration", "the old order was brought back by those who had never accepted the new"
            return "revolution", "the system itself was overthrown" + (", led by elites" if e["elite_led"] else "")
        if trad:
            return "failed restoration", "a rising to bring back the old order, defeated"
        return "failed revolution", "a movement to overthrow the system, defeated"
    mv_ = [S.orgs[m] for m in e["movements"]]
    noble = [b for b in mv_ if getattr(b, "noble", False)]
    if noble and not o["new_state"]:
        b0 = noble[0]
        won = bool(o["seized_by"]) or any(getattr(b, "outcome", "") == "took power" for b in noble)
        if any(getattr(b, "pretender", -1) >= 0 for b in noble) or "seize" in goals:
            return "dynastic war", ("lords rose for a rival claimant and put him on the throne" if won
                                    else "lords rose for a rival claimant to the crown, and lost")
        if "privileges" in goals:
            got = any(getattr(b, "outcome", "") == "charter" for b in noble)
            return "barons' revolt", ("a league of lords forced a charter of liberties from the crown" if got
                                      else "a league of lords rose for their liberties and was broken")
    if "redress" in goals and not (goals & {"seize", "secede", "warlord"}):
        got = any(getattr(b, "outcome", "") == "concession" for b in mv_)
        return "peasant revolt", ("the commons rose for redress, and the crown gave way" if got
                                  else "the commons rose for redress of their grievances, and were put down")
    if o["new_state"] is not None:
        return "war of independence", "a province broke away and became a realm"
    if "secede" in goals:
        return "secessionist revolt", "a region tried to break away"
    if goals & {"seize", "warlord"} or share("uprising", "seizure", "battle") >= 0.3:
        civil = acts.get("battle", 0) >= 3 and e["duration"] >= 1
        succeeded = bool(o["seized_by"]) or (o["ruler_change"] not in (None, "succession"))
        kind = "civil war" if civil else ("peasant revolt" if _farmers_rose(S, e) else "rebellion")
        return kind, ("the rulers were overthrown" if succeeded else "a rejection of the ruling authority, crushed")
    if share("pogrom") >= 0.3 or acts.get("pogrom", 0) >= 2:
        return "pogrom", "a mob turned on a religious minority"
    if acts.get("massacre", 0) + acts.get("lynching", 0) >= max(1, 0.3 * n):
        if acts.get("massacre", 0) > acts.get("lynching", 0):
            return "mage terror", "crowds that turned on mages were slaughtered by them"
        return "witch-hunt", "crowds hunted down mages"
    if share("mutiny") >= 0.4:
        return "mutiny", "soldiers refused their orders"
    if share("strike") >= 0.5:
        return ("strike wave" if n >= 3 or e["n_prov"] >= 2 else "strike"), "workers stopped the works"
    if acts.get("riot", 0):
        hungry = ctx["food_ratio"] >= 1.3 or ctx["famine"] > 0.004
        wave = n >= 4 or e["n_prov"] >= 2
        if hungry:
            return ("bread riots" if wave else "bread riot"), "a mass outpouring of rage over dear bread"
        return ("riots" if wave else "riot"), "a mass outpouring of violent rage"
    if acts.get("repression", 0) and deaths >= 5:
        return "massacre of protesters", "soldiers fired on a peaceful crowd"
    if acts.get("protest", 0):
        return ("protest movement" if n >= 3 else "protest"), "peaceful crowds made demands"
    return "disturbance", "scattered trouble"


# ============================================================ 2b. foresight
# what an episode looked like while it was happening, and what the history so far said it would become
FC_CLASS = {"riot": "riots", "bread riot": "bread riots", "strike": "strikes", "strike wave": "strikes",
            "protest": "protests", "protest movement": "protests"}


def fc_class(label):
    return FC_CLASS.get(label, label)


def _fc_vec(e, age):
    a = e["acts"]
    n = max(e["n_acts"], 1)
    sh = lambda *ks: sum(a.get(k, 0) for k in ks) / n
    c = e["context"]
    return [np.log1p(e["n_acts"]), np.log1p(e["peak"]), np.log1p(e["deaths"]), np.log1p(e["n_prov"]),
            np.log1p(age), sh("riot"), sh("protest"), sh("strike"),
            sh("uprising", "seizure", "battle", "skirmish", "siege"), sh("pogrom", "lynching", "massacre", "mage_attack"),
            sh("mutiny", "coup", "repression"), float(e["elite_led"]), min(c.get("food_ratio", 1.0), 3.0) - 1,
            float(e["mage_led"])] + [2.0 * float(g in e["goals"]) for g in ("revolution", "seize", "secede", "mage_coup",
                                                                            "warlord")]


def foresight(S, episodes, k=12, max_age=80):
    """At every season an episode is under way, label it again from what had happened by then (no
    hindsight), and forecast what it will become from the episodes that had already run their course:
    those that lasted at least as long and looked most like it at the same age. Their final labels,
    weighted by likeness, are the forecast. Adds e["running"] = [[tick, label], ...] (changes only)
    and e["forecast"] = [[tick, n, [[class, %], ...]], ...]. Returns how good the forecasts were."""
    A = S.log.acts_array()
    if len(A) == 0:
        return None
    kinds = np.array([ACT_KINDS[k] for k in A["kind"]])
    pol = [e for e in episodes if e["family"] == "political" and e.get("members")]
    rows = {}
    for e in pol:
        m = np.asarray(e["members"], int)
        ticks = A["tick"][m]
        order = np.argsort(ticks, kind="stable")
        m, ticks = m[order], ticks[order]
        r = []
        for t in np.unique(ticks):
            pe = _describe(S, A, kinds, m[ticks <= t], "political", horizon=int(t), context=e["context"])
            if e["outcome"].get("gov_change") is None:       # credited to another episode in hindsight
                pe["outcome"]["gov_change"] = None
            lab, _ = classify(S, pe)
            r.append((min(int(t - e["start"]), max_age - 1), int(t), _fc_vec(pe, t - e["start"] + 1), lab))
        rows[e["id"]] = r
        run = []
        for _, t, _, lab in r:
            if not run or run[-1][1] != lab:
                run.append([t, lab])
        e["running"] = run
    if len(pol) < 20:
        return None
    # each episode's look at every age (the last look so far, held until its end)
    ids = [e["id"] for e in pol]
    pos = {i: j for j, i in enumerate(ids)}
    nf = len(rows[ids[0]][0][2])
    V = np.zeros((len(ids), max_age, nf), np.float32)
    for i in ids:
        r = rows[i]
        cur = 0
        for age in range(max_age):
            while cur + 1 < len(r) and r[cur + 1][0] <= age:
                cur += 1
            V[pos[i], age] = r[cur][2]
    final = np.array([rows[i][-1][2] for i in ids], float)
    sd = final.std(0)
    sd[sd == 0] = 1
    V /= sd.astype(np.float32)
    end = np.array([e["end"] for e in pol])
    dur = np.array([e["end"] - e["start"] for e in pol])
    cls = np.array([fc_class(e["label"]) for e in pol])
    hits = []
    for e in pol:
        fc = []
        r = rows[e["id"]]
        mid = r[len(r) // 2][1] if r else None
        for age, t, vec, _ in r:
            cand = np.flatnonzero((end < t) & (dur >= age))
            if len(cand) < 5:
                cand = np.flatnonzero(end < t)
            if len(cand) < 5:
                continue
            d = np.sqrt(((V[cand, age] - np.asarray(vec, np.float32) / sd) ** 2).sum(1))
            near = cand[np.argsort(d)[:k]]
            wts = 1 / (np.sort(d)[:k] + 0.5)
            tally = defaultdict(float)
            for c, wv in zip(cls[near], wts):
                tally[c] += wv
            tot = sum(tally.values())
            top = sorted(tally.items(), key=lambda kv: -kv[1])[:3]
            fc.append([t, int(len(cand)), [[c, int(round(100 * v / tot))] for c, v in top]])
            if t == mid:
                base = Counter(cls[cand]).most_common(1)[0][0]
                hits.append((top[0][0] == fc_class(e["label"]), base == fc_class(e["label"])))
        e["forecast"] = fc
    if not hits:
        return None
    h = np.array(hits, float)
    return dict(n=len(hits), accuracy=float(h[:, 0].mean()), base_rate=float(h[:, 1].mean()))


def _farmers_rose(S, e):
    return any(getattr(S.orgs[m], "leader_occ", -1) == OCC["farmer"] for m in e["movements"])


def _pop_at(S, year):
    sr = S.stats.series
    ys = sr["year"]
    if not ys:
        return 1
    i = min(max(year - ys[0], 0), len(ys) - 1)
    return sr["population"][i]


def name_episode(S, e):
    """A name a historian might give it."""
    lab = e["label"]
    y0, y1 = e["start_year"], e["end_year"]
    place = _pname(S, _mode(e["provinces"], e["provinces"][0] if e["provinces"] else -1)) if e["provinces"] else ""
    realm = _sname(S, e["state"]) if e["state"] >= 0 else ""
    if e["family"] == "war":
        a, b = _sname(S, e["attacker"]), _sname(S, e["defender"])
        if lab == "war of succession":
            return f"the War of the {b} Succession ({_years(y0, y1)})"
        if lab == "war of inheritance" and e.get("claim_provs"):
            return f"the War for {_pname(S, e['claim_provs'][0])} ({_years(y0, y1)})"
        if lab == "war of religion":
            return f"the Holy War of {a} against {b} ({_years(y0, y1)})"
        if lab == "war of alliance":
            return f"{a}'s War in Aid of {_sname(S, e['ally_of']) if e.get('ally_of', -1) >= 0 else 'its Kin'} ({_years(y0, y1)})"
        return f"the {'Great ' if lab == 'great war' else ''}War of {a} and {b} ({_years(y0, y1)})"
    mv = [S.orgs[m] for m in e["movements"]]
    if lab == "restoration":
        return f"the Restoration of {y0} in {realm}"
    if lab == "failed restoration":
        return f"the Loyalist Rising of {y0} in {realm}"
    if lab in ("revolution", "failed revolution"):
        ideo = e["ideologies"][0].capitalize() + " " if e["ideologies"] else ""
        return f"the {ideo}{'Revolution' if lab == 'revolution' else 'Rising'} of {y0} in {realm}"
    if lab == "dynastic war" and mv:
        pret = next((int(b.pretender) for b in mv if getattr(b, "pretender", -1) >= 0), -1)
        who = S.name(pret).split()[-1] if pret >= 0 else realm
        return f"the {who} War ({_years(y0, y1)})" if pret >= 0 else f"the {realm} Succession War ({_years(y0, y1)})"
    if lab == "barons' revolt" and mv:
        return f"the Barons' War in {realm} ({_years(y0, y1)})"
    if lab == "peasant revolt" and mv:
        return f"the Rising of {place or realm} ({_years(y0, y1)})"
    if lab in ("rebellion", "civil war", "peasant revolt", "secessionist revolt", "war of independence") and mv:
        base = mv[0].name
        base = base[4:] if base.startswith("the ") else base
        title = {"civil war": "Civil War", "war of independence": "War of Independence"}.get(lab)
        if title:
            return f"the {realm} {title} ({_years(y0, y1)})"
        return f"{base[0].upper() + base[1:]} ({_years(y0, y1)})"
    titles = {"bread riots": "Bread Riots", "bread riot": "Bread Riot", "riots": "Riots", "riot": "Riot",
              "strike wave": "Strike Wave", "strike": "Strike", "pogrom": "Pogrom", "witch-hunt": "Witch-hunt",
              "mage terror": "Mage Terror", "mutiny": "Mutiny", "protest movement": "Protests", "protest": "Protest",
              "massacre of protesters": "Massacre", "coup": "Coup", "mage coup": "Mage Coup",
              "insurgency": "Insurgency", "brigandage": "Brigandage", "disturbance": "Disturbance"}
    t = titles.get(lab, lab.title())
    if lab in ("coup", "mage coup"):
        return f"the {t} of {y0} in {realm}"
    return f"the {place} {t} of {_years(y0, y1)}"


def significance(S, e):
    """How much a historian would care: deaths, size and consequences relative to the world."""
    pop = max(_pop_at(S, e["start_year"]), 1)
    o = e["outcome"]
    s = np.log1p(e["deaths"] * 1e4 / pop) + 0.5 * np.log1p(e["peak"] * 1e3 / pop) + 0.3 * np.log1p(e["n_prov"])
    if e["family"] == "war":
        s += 1.0 + 0.5 * o.get("provinces_changed", 0)
    else:
        s += 3.0 * bool(o["gov_change"]) + 2.0 * bool(o["seized_by"]) + 2.0 * (o["new_state"] is not None) \
            + 1.0 * bool(o["ruler_change"]) + 0.8 * bool(o["concession"])
        if e["family"] == "banditry":
            s -= 1.5
    return float(s)


# ============================================================== 3. unsupervised types
FEATURES = ["log peak", "log deaths", "log duration", "provinces", "crowd share", "violent share", "armed share",
            "strike share", "repression share", "organized", "elite-led", "changed rulers", "changed system",
            "dear bread", "at war"]


def feature_matrix(episodes):
    rows = []
    for e in episodes:
        a, n = e["acts"], max(e["n_acts"], 1)
        o, c = e["outcome"], e["context"]
        rows.append([
            np.log1p(e["peak"]), np.log1p(e["deaths"]), np.log1p(e["duration"] * 4), np.log1p(e["n_prov"]),
            sum(a.get(k, 0) for k in ("protest", "strike")) / n,
            sum(a.get(k, 0) for k in ("riot", "pogrom", "lynching", "massacre")) / n,
            sum(a.get(k, 0) for k in ("uprising", "seizure", "coup", "battle", "siege")) / n,
            a.get("strike", 0) / n, a.get("repression", 0) / n,
            float(bool(e["movements"])), float(e["elite_led"]),
            float(bool(o.get("seized_by")) or bool(o.get("ruler_change"))), float(bool(o.get("gov_change"))),
            float(c.get("food_ratio", 1.0) >= 1.3 or c.get("famine", 0) > 0.004), float(c.get("at_war", False))])
    return np.array(rows, float)


def typology(episodes, seed=0, kmax=8):
    """Cluster episodes without using the labels, then see how the clusters line up with them."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    eps = [e for e in episodes if e["family"] == "political"]
    if len(eps) < 12:
        return None
    X = feature_matrix(eps)
    sd = X.std(0)
    sd[sd == 0] = 1
    Z = (X - X.mean(0)) / sd
    best = None
    rng = np.random.default_rng(seed)
    samp = rng.choice(len(Z), min(len(Z), 2000), replace=False)
    for k in range(3, min(kmax, len(eps) // 4) + 1):
        km = KMeans(n_clusters=k, n_init=8, random_state=seed).fit(Z)
        s = silhouette_score(Z[samp], km.labels_[samp]) if len(set(km.labels_[samp])) > 1 else -1
        if best is None or s > best[0]:
            best = (s, k, km)
    s, k, km = best
    labels = [e["label"] for e in eps]
    clusters = []
    for c in range(k):
        m = km.labels_ == c
        mz = Z[m].mean(0)
        order = np.argsort(-np.abs(mz))
        traits = []
        for j in order[:4]:
            if abs(mz[j]) < 0.35:
                break
            traits.append(("high " if mz[j] > 0 else "low ") + FEATURES[j])
        comp = Counter(np.array(labels)[m]).most_common(3)
        clusters.append(dict(id=c, size=int(m.sum()), traits=traits, labels=comp,
                             example=eps[int(np.flatnonzero(m)[np.argmax([eps[i]["significance"]
                                                                          for i in np.flatnonzero(m)])])]["name"]))
    for e, c in zip(eps, km.labels_):
        e["cluster"] = int(c)
    ari = adjusted_rand_score(labels, km.labels_)
    return dict(k=k, silhouette=float(s), ari=float(ari), clusters=clusters, n=len(eps))


# ============================================================== 4. economic episodes
def economic_episodes(S):
    out = []
    rows = S._prov_year
    sr = S.stats.series
    years = np.array(sr["year"])
    if rows is not None and len(rows):
        # famines: provinces losing 2% or more of their people to hunger in a year (the poor are
        # always hungry; a famine is when hunger kills in numbers), joined across neighbouring
        # provinces and consecutive years
        rate = rows["famine"] / np.maximum(rows["pop"], 1)
        bad = np.flatnonzero((rate >= 0.02) & (rows["famine"] >= 5))
        if len(bad):
            adj = S.world.prov_adj
            parent = list(range(len(bad)))

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            key = {(int(rows["y"][b]), int(rows["p"][b])): i for i, b in enumerate(bad)}
            for i, b in enumerate(bad):
                y, p = int(rows["y"][b]), int(rows["p"][b])
                for q in list(adj[p]) + [p]:
                    for dy in (0, 1):
                        j = key.get((y + dy, int(q)))
                        if j is not None and j != i:
                            parent[find(i)] = find(j)
            groups = defaultdict(list)
            for i, b in enumerate(bad):
                groups[find(i)].append(b)
            for g in groups.values():
                g = np.array(g)
                ys = rows["y"][g]
                ps = sorted(set(int(p) for p in rows["p"][g]))
                deaths = int(rows["famine"][g].sum())
                exported = float(rows["exports"][g].sum())
                y0, y1 = int(ys.min()), int(ys.max())
                cause = _famine_cause(S, ps, y0, y1, exported)
                if deaths < 20:
                    continue
                out.append(dict(kind="famine", start_year=y0, end_year=y1, provinces=ps, deaths=deaths,
                                exported=exported, cause=cause,
                                name=f"the {_pname(S, ps[0])} Famine of {_years(y0, y1)}"))
    # dear years: bread far above its recent level across the world
    fp = np.array(sr["food_price"])
    for i in range(10, len(fp)):
        base = np.median(fp[i - 10:i])
        if fp[i] > 1.35 * base and (i == 10 or fp[i - 1] <= 1.35 * np.median(fp[max(0, i - 11):i - 1])):
            out.append(dict(kind="dearth", start_year=int(years[i]), end_year=int(years[i]), provinces=[],
                            deaths=int(sr["famine_deaths"][i]), ratio=float(fp[i] / base),
                            name=f"the Dear Year of {int(years[i])}"))
    # waves of bankruptcy
    fc = np.array(sr["firm_closures"], float)
    nf = np.maximum(np.array(sr["firms"], float), 1)
    rate = fc / nf
    for i in range(10, len(rate)):
        mu, sd = rate[i - 10:i].mean(), rate[i - 10:i].std() + 1e-6
        if fc[i] >= 5 and rate[i] > mu + 2.2 * sd and rate[i] > 0.12:
            out.append(dict(kind="panic", start_year=int(years[i]), end_year=int(years[i]), provinces=[],
                            deaths=0, closures=int(fc[i]), share=float(rate[i]),
                            name=f"the Panic of {int(years[i])}"))
    # sovereign debt crises: defaults, several realms at once is a crisis
    d_years = defaultdict(list)
    for c in S.log.changes:
        if c["kind"] == "default":
            d_years[c["year"]].append(c["state"])
    seen = set()
    for y in sorted(d_years):
        if y in seen:
            continue
        group = [s for yy in range(y, y + 3) for s in d_years.get(yy, [])]
        for yy in range(y, y + 3):
            seen.add(yy)
        if len(set(group)) >= 2:
            out.append(dict(kind="debt crisis", start_year=y, end_year=y + 2, provinces=[], deaths=0,
                            states=sorted(set(group)), name=f"the Debt Crisis of {y}"))
    for n in S.log.notes:
        if n["kind"] == "rush":
            out.append(dict(kind="gold rush", start_year=n["year"], end_year=n["year"], provinces=[n.get("prov", -1)],
                            deaths=0, name=f"the {_pname(S, n.get('prov', -1))} Gold Rush of {n['year']}"))
        elif n["kind"] == "pandemic":
            out.append(dict(kind="pandemic", start_year=n["year"], end_year=n["year"],
                            provinces=n.get("provinces", []), deaths=0, name=f"the Great Pestilence of {n['year']}"))
    out.sort(key=lambda e: e["start_year"])
    return out


def _famine_cause(S, provs, y0, y1, exported):
    tags = []
    for n in S.log.notes:
        if n["kind"] == "drought" and y0 - 1 <= n["year"] <= y1 and set(n.get("provinces", [])) & set(provs):
            tags.append("drought")
            break
    sts = set(int(S.prov_owner[p]) for p in provs)
    for c in S.log.changes:
        if c["kind"] == "war" and y0 - 1 <= c["year"] <= y1 and (c["state"] in sts or c.get("enemy") in sts):
            tags.append("war")
            break
    if exported > 0.5:
        tags.append("grain exported while people starved")
    return tags or ["poverty"]


# ============================================================== 5. eras
ERA_SERIES = [("growth", "population growth"), ("wage", "living standards"), ("violence", "political violence"),
              ("war", "war"), ("hunger", "hunger"), ("invention", "invention"), ("industry", "industry"),
              ("turnover", "changes of regime")]


def era_matrix(S, episodes):
    sr = S.stats.series
    years = np.array(sr["year"])
    T = len(years)
    pop = np.maximum(np.array(sr["population"], float), 1)
    g = np.diff(np.log(pop), prepend=np.log(pop[0]))
    wage = np.log(np.maximum(np.array(sr["real_wage"], float), 1e-3))
    viol = np.zeros(T)
    war = np.zeros(T)
    for e in episodes:
        i0 = min(max(e["start_year"] - years[0], 0), T - 1)
        i1 = min(max(e["end_year"] - years[0], 0), T - 1)
        span = i1 - i0 + 1
        if e["family"] == "war":
            war[i0:i1 + 1] += e["deaths"] / span
        elif e["family"] == "political":
            viol[i0:i1 + 1] += (e["deaths"] + 0.05 * e["peak"]) / span
    viol = np.log1p(viol / pop * 1e4)
    war = np.log1p(war / pop * 1e4)
    hunger = np.log1p(np.array(sr["famine_deaths"], float) / pop * 1e4)
    inv = np.diff(np.array(sr["inventions"], float), prepend=0)
    firms = np.array(sr["n_laborer"], float) / pop           # the factory workforce
    turn = np.zeros(T)
    for c in S.log.changes:
        if c["kind"] in ("government", "seizure", "coup", "new_state", "end"):
            i = c["year"] - years[0]
            if 0 <= i < T:
                turn[i] += 1
    X = np.column_stack([g, wage, viol, war, hunger, np.log1p(inv), firms, turn])
    return years, X


def segment(Z, min_len=15, max_segments=8, penalty=None):
    """Binary segmentation: cut the multivariate series where the means change most."""
    T, d = Z.shape
    if penalty is None:
        penalty = 2.0 * d * np.log(T)

    def cost(a, b):
        seg = Z[a:b]
        return float(((seg - seg.mean(0)) ** 2).sum())
    cuts = [0, T]
    while len(cuts) - 1 < max_segments:
        best = None
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 2 * min_len:
                continue
            base = cost(a, b)
            for t in range(a + min_len, b - min_len + 1):
                gain = base - cost(a, t) - cost(t, b)
                if best is None or gain > best[0]:
                    best = (gain, t)
        if best is None or best[0] < penalty:
            break
        cuts = sorted(cuts + [best[1]])
    return cuts


def eras(S, episodes):
    years, X = era_matrix(S, episodes)
    if len(years) < 30:
        return [dict(start=int(years[0]), end=int(years[-1]), name="The Whole Age", traits=[])]
    # smooth and standardize
    k = 5
    Xs = np.array([np.convolve(col, np.ones(k) / k, mode="same") for col in X.T]).T
    sd = Xs.std(0)
    sd[sd == 0] = 1
    Z = (Xs - Xs.mean(0)) / sd
    cuts = segment(Z)
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        m = Z[a:b].mean(0)
        trend_wage = X[b - 1, 1] - X[a, 1]
        traits = sorted([(m[j], ERA_SERIES[j][0]) for j in range(len(m))], key=lambda t: -abs(t[0]))
        out.append(dict(start=int(years[a]), end=int(years[b - 1]), means=m, traits=traits,
                        name=_era_name(m, trend_wage), wage_change=float(np.exp(trend_wage))))
    return out


def _era_name(m, wage_trend):
    f = dict(zip([s[0] for s in ERA_SERIES], m))
    parts = []
    if f["war"] > 0.6 and f["violence"] > 0.6:
        parts.append("Fire and Sword")
    elif f["war"] > 0.6:
        parts.append("War")
    elif f["violence"] > 0.6 or f["turnover"] > 0.6:
        parts.append("Revolutions" if f["turnover"] > 0.6 else "Strife")
    if f["hunger"] > 0.6:
        parts.append("Hunger")
    if f["industry"] > 0.6 or f["invention"] > 0.8:
        parts.append("Machines" if f["industry"] > 0.6 else "Invention")
    if not parts:
        if f["war"] < -0.4 and f["violence"] < -0.4:
            parts.append("the Long Peace")
        elif f["growth"] > 0.5:
            parts.append("Growth")
        elif wage_trend > 0.15:
            parts.append("Improvement")
        elif wage_trend < -0.15:
            parts.append("Decline")
        else:
            parts.append("Quiet")
    if len(parts) == 1:
        p = parts[0]
        return p[0].upper() + p[1:] if p.startswith("the ") else f"An Age of {p}"
    return f"An Age of {parts[0]} and {parts[1]}"


# ============================================================== 6. factions
def factions(S, snap=None, seed=0):
    """Communities in the web of patronage and kinship among the notables of each realm."""
    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    data = snap if snap is not None else notable_table(S)
    if data is None or len(data["pid"]) == 0:
        return {}
    pid = data["pid"]
    pos = {int(p): i for i, p in enumerate(pid)}
    G = nx.Graph()
    for i in range(len(pid)):
        G.add_node(i)
    for i in range(len(pid)):
        for col, w in (("patron", 2.0), ("spouse", 3.0), ("mother", 2.0), ("father", 2.0)):
            j = pos.get(int(data[col][i]), -1)
            if j >= 0 and j != i:
                G.add_edge(i, j, weight=G.get_edge_data(i, j, {"weight": 0})["weight"] + w)
    # clients of the same patron know each other
    by_patron = defaultdict(list)
    for i in range(len(pid)):
        by_patron[int(data["patron"][i])].append(i)
    for pat, members in by_patron.items():
        if pat < 0 or len(members) < 2:
            continue
        for a, b in zip(members[:-1], members[1:]):
            G.add_edge(a, b, weight=G.get_edge_data(a, b, {"weight": 0})["weight"] + 1.0)
    out = {}
    for si in sorted(set(int(s) for s in data["state"] if s >= 0)):
        nodes = [i for i in range(len(pid)) if data["state"][i] == si]
        if len(nodes) < 4:
            continue
        H = G.subgraph(nodes)
        comms = louvain_communities(H, weight="weight", seed=seed)
        comms = sorted(comms, key=len, reverse=True)
        desc = []
        for c in comms[:5]:
            c = list(c)
            if len(c) < 2:
                continue
            lead = max(c, key=lambda i: data["status"][i])
            occ = Counter(OCC_NAME.get(int(data["occ"][i]), "?") for i in c).most_common(2)
            house = Counter(int(data["house"][i]) for i in c).most_common(1)[0]
            desc.append(dict(size=len(c), leader=int(pid[lead]), occupations=occ, house=house[0],
                             house_share=house[1] / len(c),
                             religion=Counter(int(data["religion"][i]) for i in c).most_common(1)[0][0],
                             ideology=Counter(int(data["ideology"][i]) for i in c).most_common(1)[0][0],
                             wealth=float(np.sum([data["wealth"][i] for i in c]))))
        out[si] = dict(n=len(nodes), factions=desc, modularity=float(nx.algorithms.community.modularity(
            H, comms, weight="weight")) if H.number_of_edges() else 0.0)
    return out


def notable_table(S):
    from .elites import status_score
    pp = S.pp
    m = pp.alive & pp.notable
    if not m.any():
        return None
    idx = np.flatnonzero(m)
    s = status_score(S)
    return dict(pid=pp.pid[idx].copy(), patron=pp.patron[idx].copy(), spouse=pp.spouse[idx].copy(),
                mother=pp.mother[idx].copy(), father=pp.father[idx].copy(),
                state=S.prov_owner[pp.prov[idx]].copy(), occ=pp.occ[idx].copy(), religion=pp.religion[idx].copy(),
                ideology=pp.ideology[idx].copy(), house=pp.house[idx].copy(), wealth=pp.wealth[idx].copy(),
                status=s[idx].copy())


# ============================================================== 7. scorecard
def _smooth10(x):
    x = np.asarray(x, float)
    if len(x) < 10:
        return x
    pad = np.concatenate([np.full(5, x[0]), x, np.full(4, x[-1])])
    return np.convolve(pad, np.ones(10) / 10, mode="valid")


def scorecard(S, episodes, econ):
    """Regularities of real history, checked against this one. Each line: what historians found,
    what this world did, and whether it matches."""
    sr = {k: np.array(v, float) for k, v in S.stats.series.items()}
    years = sr["year"].astype(int)
    T = len(years)
    cards = []

    def card(name, finding, value, ok, source):
        cards.append(dict(name=name, finding=finding, value=value, ok=ok, source=source))

    if T < 60:
        return cards
    half = T // 2
    fifty = min(50, T // 3)
    # 1 the Malthusian "positive check": before industry, dear bread killed; afterwards it didn't
    lev = sr.get("industry_lever", np.ones(T))
    pop = np.maximum(sr["population"], 1)
    cdr = sr["deaths"] / pop
    fp = np.log(np.maximum(sr["food_price"], 1e-6))
    dfp = fp - _smooth10(fp)
    dcdr = cdr - _smooth10(cdr)
    pre = np.flatnonzero(lev < 2.0)
    post = np.flatnonzero(lev >= 4.0)
    if len(pre) > 25:
        r_pre = float(np.corrcoef(dfp[pre], dcdr[pre])[0, 1]) if dfp[pre].std() > 0 else 0.0
        r_post = float(np.corrcoef(dfp[post], dcdr[post])[0, 1]) if len(post) > 25 and dfp[post].std() > 0 else None
        tail = f", {r_post:+.2f} after" if r_post is not None else ""
        card("Malthusian positive check", "before industry, years of dear bread were years of high mortality; "
             "the link fades once economies industrialize", f"price–mortality correlation {r_pre:+.2f} before{tail}",
             r_pre > 0.1 and (r_post is None or r_post < r_pre), "Malthus 1798; Galloway 1988")
    # 2 escape
    w0 = np.median(sr["real_wage"][:20])
    w1 = np.median(sr["real_wage"][-20:])
    card("Escape from Malthus", "real wages end far above where they began once industry spreads",
         f"real wage ×{w1 / max(w0, 1e-6):.1f} from the first to the last 20 years", w1 > 2 * w0,
         "Allen 2009; Clark 2007")
    # 3 homicide decline
    h0 = sr["homicide_rate"][:fifty].mean()
    h1 = sr["homicide_rate"][-fifty:].mean()
    card("Decline of homicide", "killings fall steeply as states gain control and manners soften",
         f"{h0:.1f} → {h1:.1f} per 100,000 (first vs last {fifty} years)", h1 < 0.6 * h0,
         "Eisner 2003; Elias")
    # 4 market integration
    d = sr.get("food_price_dispersion")
    if d is not None and len(d) == T:
        d0, d1 = d[:fifty].mean(), d[-fifty:].mean()
        card("Markets integrate", "grain prices in different provinces converge as transport improves",
             f"price dispersion {d0:.2f} → {d1:.2f}", d1 < 0.8 * d0, "O'Rourke & Williamson 1999")
    # 5 demographic transition
    e0 = sr.get("life_expectancy")
    tfr = sr.get("tfr")
    if e0 is not None and tfr is not None:
        e_s = np.convolve(e0, np.ones(10) / 10, mode="same")
        f_s = np.convolve(tfr, np.ones(10) / 10, mode="same")
        base_e, base_f = e_s[5:15].mean(), f_s[5:15].mean()
        ie = np.flatnonzero(e_s[5:] > base_e * 1.12)
        if_ = np.flatnonzero(f_s[5:] < base_f * 0.8)
        ye = int(years[ie[0] + 5]) if len(ie) else None
        yf = int(years[if_[0] + 5]) if len(if_) else None
        ok = ye is not None and (yf is None or yf >= ye)
        card("Demographic transition", "deaths fall first, births later, so populations boom in between",
             f"life expectancy up 12% by {ye or 'never'}; births down 20% by {yf or 'never'}", ok,
             "Notestein 1945; Chesnais 1992")
    # 6 structural change
    fs = sr.get("farm_share")
    if fs is not None:
        card("Leaving the land", "the share of people farming falls as productivity rises",
             f"farm share {fs[:10].mean():.0%} → {fs[-10:].mean():.0%}", fs[-10:].mean() < 0.7 * fs[:10].mean(),
             "Kuznets 1966")
    # 7 entitlement famines
    fam = [e for e in econ if e["kind"] == "famine"]
    if fam:
        exp_deaths = sum(e["deaths"] for e in fam if "grain exported while people starved" in e["cause"])
        tot = sum(e["deaths"] for e in fam)
        card("Famine amid plenty", "many famines are failures of entitlement, not of food: grain leaves "
             "starving districts", f"{exp_deaths / max(tot, 1):.0%} of famine deaths came while grain was exported",
             exp_deaths > 0, "Sen 1981")
    # 8 mass action is rare
    pol = [e for e in episodes if e["family"] == "political"]
    big = [e for e in pol if e["label"] in ("revolution", "civil war", "rebellion", "war of independence",
                                             "peasant revolt", "failed revolution")]
    state_years = sum(1 for _ in S.stats.state_rows)
    per_century = len(big) / max(state_years, 1) * 100
    card("Revolt is rare", "grievance is everywhere but mass revolt is rare: the threshold for joining is high",
         f"{per_century:.1f} rebellions and revolutions per realm per century", 0.2 <= per_century <= 4,
         "Granovetter 1978; Kuran 1991")
    # 9 revolutions follow fiscal crisis or lost wars
    revs = [e for e in pol if e["label"] in ("revolution", "coup", "civil war") or e["outcome"]["gov_change"]]
    if revs:
        primed = sum(1 for e in revs if e["context"].get("default_before") or e["context"].get("at_war"))
        card("States break first", "revolutions and coups come after bankruptcy or war has weakened the state",
             f"{primed}/{len(revs)} followed a default or came in wartime", primed / len(revs) >= 0.3,
             "Skocpol 1979; Goldstone 1991")
    # 10 wealth
    g = sr["gini_wealth"][-10:].mean()
    t1 = sr["top1_share"][-10:].mean()
    card("Skewed fortunes", "wealth is far more unequal than income, with a heavy upper tail",
         f"wealth Gini {g:.2f}, top 1% hold {t1:.0%}", 0.55 <= g <= 0.92 and 0.1 <= t1 <= 0.6,
         "Pareto 1896; Piketty 2014")
    # 11 status persistence
    hs = S.stats.house_status
    ks = sorted(hs)
    corr = []
    for a, b in zip(ks[:-3], ks[3:]):
        common = set(hs[a]) & set(hs[b])
        if len(common) > 20:
            x = np.array([hs[a][h] for h in common])
            y = np.array([hs[b][h] for h in common])
            if x.std() > 0 and y.std() > 0:
                corr.append(np.corrcoef(x, y)[0, 1])
    if corr:
        r = float(np.mean(corr))
        card("Status persists", "family standing carries across generations far more than mobility studies "
             "of single generations suggest", f"house status correlation across 30 years {r:.2f}", 0.4 <= r <= 0.95,
             "Clark 2014")
    # 12 multiple discovery and accelerating invention
    md = len(getattr(S, "multiple_discoveries", []))
    card("Multiple discovery", "the same invention is often made independently once its pieces exist",
         f"{md} independent re-inventions", md >= 1, "Ogburn & Thomas 1922; Merton 1961")
    inv = np.diff(sr["inventions"], prepend=0)
    card("Invention accelerates", "new technology is built from old, so the pace of invention rises",
         f"{inv[:half].sum():.0f} inventions in the first half, {inv[half:].sum():.0f} in the second",
         inv[half:].sum() > inv[:half].sum(), "Arthur 2009; Kauffman 2000")
    # 13 war sizes
    wars = [e for e in episodes if e["family"] == "war" and e["deaths"] > 0]
    if len(wars) >= 5:
        dd = np.sort([e["deaths"] for e in wars])
        ratio = dd[-1] / max(np.median(dd), 1)
        card("Few wars, most deaths", "war deaths follow a heavy-tailed law: the largest war dwarfs the typical one",
             f"largest war {dd[-1]:,} dead, {ratio:.0f}× the median", ratio >= 5, "Richardson 1948; Clauset 2018")
    # 15 noble houses die out in the male line
    y0, y1 = int(years[0]), int(years[-1])
    titled = [h for h in S.houses if getattr(h, "counties_ever", 0) > 0]
    if len(titled) >= 12:
        at_risk = fails = 0
        for h in titled:
            end = h.extinct if h.extinct >= 0 else (h.ended if h.ended >= 0 else y1)
            at_risk += max(1, end - max(int(h.founded), y0))
            fails += int(h.extinct >= 0 or h.ended >= 0)
        per_gen = 1 - np.exp(-25 * fails / max(at_risk, 1))
        first = [h for h in titled if h.founded <= y0]
        left = sum(1 for h in first if h.alive and h.extinct < 0)
        card("Noble lines fail", "about a quarter of noble families died out in the male line every generation; "
             "the peerage was kept up only by new creations",
             f"{100 * per_gen:.0f}% of titled houses failed in the male line per generation; {left} of the "
             f"{len(first)} founding houses still have a man of the name after {T} years",
             0.1 <= per_gen <= 0.4, "McFarlane 1973")
    # 16 how kings die
    ended = [r for r in getattr(S, "reign_ends", []) if r.get("life", True)]
    if len(ended) >= 15:
        viol = sum(1 for r in ended if r["how"] == "killed")
        dep = sum(1 for r in ended if r["how"] == "deposed")
        early = [r for r in ended if r["year"] < y0 + T // 2]
        late = [r for r in ended if r["year"] >= y0 + T // 2]
        fe = sum(1 for r in early if r["how"] != "natural") / max(len(early), 1)
        fl = sum(1 for r in late if r["how"] != "natural") / max(len(late), 1)
        share = (viol + dep) / len(ended)
        card("Uneasy lies the head", "about one European monarch in five died by violence, and a king's chance "
             "of it fell century by century",
             f"{viol} of {len(ended)} rulers killed and {dep} deposed ({100 * share:.0f}%); "
             f"{100 * fe:.0f}% in the first half, {100 * fl:.0f}% in the second", 0.08 <= share <= 0.45,
             "Eisner 2011")
    # 17 what wars are about
    allw = [e for e in episodes if e["family"] == "war"]
    if len(allw) >= 8:
        dyn = lambda ws: sum(1 for e in ws if e.get("cb") in ("crown", "county")) / max(len(ws), 1)
        mid = y0 + T // 2
        a_, b_ = [e for e in allw if e["start_year"] < mid], [e for e in allw if e["start_year"] >= mid]
        card("Wars over inheritance", "dynastic and territorial claims were the commonest cause of war before "
             "the 18th century and faded after it",
             f"{100 * dyn(a_):.0f}% of {len(a_)} wars in the first half were fought for a claim of blood, "
             f"{100 * dyn(b_):.0f}% of {len(b_)} in the second", dyn(a_) >= 0.4 and (dyn(b_) <= dyn(a_) or len(b_) < 3),
             "Holsti 1991")
    # 18 risings of the commons seldom win
    pr = [e for e in pol if e["label"] == "peasant revolt"]
    if len(pr) >= 5:
        won = sum(1 for e in pr if "gave way" in e.get("why", "") or e["outcome"].get("gov_change"))
        card("Peasant revolts fail", "risings of the commons were many and almost always put down; what they won "
             "was usually taken back",
             f"{won} of {len(pr)} risings of the commons won concessions", won / len(pr) <= 0.4,
             "Mousnier 1970; Scott 1985")
    # 14 rank-size
    snap = S.stats.snapshots.get(max(S.stats.snapshots)) if S.stats.snapshots else None
    if snap is not None:
        pop = np.bincount(S.world.prov_map.ravel()[S.world.prov_map.ravel() >= 0],
                          snap["pop"].ravel()[S.world.prov_map.ravel() >= 0], minlength=S.world.n_prov)
        pop = np.sort(pop[pop > 0])[::-1][:30]
        if len(pop) >= 10:
            b = -np.polyfit(np.log(np.arange(1, len(pop) + 1)), np.log(pop), 1)[0]
            card("Rank and size", "the nth-largest place is about 1/n the size of the largest (Zipf)",
                 f"rank-size exponent {b:.2f} across the 30 largest provinces", 0.5 <= b <= 1.5, "Zipf 1949")
    return cards


# ============================================================== everything
def analyze(S):
    """Run the whole hindsight pass. Returns a dict the report and chronicle read from."""
    py = S.stats.prov_year
    if py:
        arr = np.array(py, float)
        S._prov_year = dict(y=arr[:, 0].astype(int), p=arr[:, 1].astype(int), food=arr[:, 2], famine=arr[:, 3],
                            exports=arr[:, 4], pop=arr[:, 5])
    else:
        S._prov_year = None
    episodes = build_episodes(S)
    # one change of government is credited to one episode only: the biggest that was under way
    claims = defaultdict(list)
    for e in episodes:
        t = e["outcome"].get("gov_tick")
        if t is not None:
            claims[t].append(e)
    for t, es in claims.items():
        best = max(es, key=lambda e: (e["volume"] + 50 * e["deaths"], -abs(e["end"] - t[0])))
        for e in es:
            if e is not best:
                e["outcome"]["gov_change"] = None
                e["outcome"]["gov_tick"] = None
    for e in episodes:
        e["label"], e["why"] = classify(S, e)
        e["name"] = name_episode(S, e)
        e["significance"] = significance(S, e)
    types = typology(episodes)
    fore = foresight(S, episodes)
    econ = economic_episodes(S)
    era_list = eras(S, episodes)
    facs = factions(S)
    cards = scorecard(S, episodes, econ)
    return dict(episodes=episodes, typology=types, economic=econ, eras=era_list, factions=facs, scorecard=cards,
                label_counts=Counter(e["label"] for e in episodes), foresight=fore)
