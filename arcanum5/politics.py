"""States as institutions built from people.

A state's reach is what its officials and soldiers actually do: how competent, honest and loyal
they are, and how far each province is from the capital. Taxes come in where control is good and
people trust the state; corrupt officials skim. Rulers are real people whose personalities set
budgets, taxes and responses. Succession follows the government type; when no rule produces an
heir, someone else's house takes the crown."""

import numpy as np

from . import names, nobility
from .config import GD, GOVERNMENTS, ID, OCC, SK
from .economy import credit_income

TITLES = {"Monarchy": ("King", "Queen", "Kingdom"), "Mage-ruled": ("Archmage", "Archmage", "Archmagistry"),
          "Council": ("First Councillor", "First Councillor", "Republic"),
          "Commune": ("Chairman", "Chairwoman", "Commune"), "Theocracy": ("Hierarch", "Hierarch", "Holy State"),
          "Junta": ("General", "General", "Military Government"), "Warlord": ("Warlord", "Warlord", "Warlordship")}


def realm_title(st):
    return f"{TITLES[st.gov][2]} of {st.name}"


def ruler_title(S, st):
    i = S.pp.one(st.leader)
    female = bool(S.pp.female[i]) if i >= 0 else False
    return TITLES[st.gov][1 if female else 0]


# ---------------------------------------------------------------------- setup
def setup(S):
    for si, st in enumerate(S.states):
        choose_ruler(S, si, "founding", quiet=True)
        set_targets(S, si, first=True)
        pick_council(S, si)
    station(S)
    tick(S)


def realm_people(S, si, min_age=18):
    pp = S.pp
    return np.flatnonzero(pp.alive & (S.prov_owner[pp.prov] == si) & (S.age >= min_age))


def school_norm(S, si):
    """How much schooling a government of this age can imagine paying for: little while books are
    copied by hand, the full measure once printing and the schoolmaster's craft have matured."""
    s0 = S.P.get("schooling_scale", 1.0)
    if s0 >= 1:
        return 1.0
    st = S.states[si]
    lev = st.levers.get("education", 1.0) if st.levers else 1.0
    return float(np.clip(s0 + (1 - s0) * (lev - 1.0) / 1.0, s0, 1.0))


def choose_ruler(S, si, reason, quiet=False, forced=None):
    """Find the next ruler under this government's rule of succession."""
    st = S.states[si]
    pp = S.pp
    succ = GOVERNMENTS[st.gov]["succession"]
    mine = realm_people(S, si)
    prev = st.leader
    pick = -1
    new_house = False
    orderly = reason in ("succession", "start") and forced is None
    if forced is not None:
        pick = forced
    elif len(mine) == 0:
        pick = -1
    elif succ == "hereditary":
        # by the realm's law of inheritance, through the register of kin (see nobility.py)
        pick, how, new_house = nobility.crown_succession(S, si, prev)
        if pick == -2:                   # the crown passed to another king: the realms are united
            return -1
        if reason == "succession":
            reason = how
        if pick is None or pick < 0:     # no lords left to choose from: the richest man takes it
            pool = mine[pp.occ[mine] != OCC["mage"]]
            if len(pool):
                pick = pool[np.argmax(pp.wealth[pool] * (1 + 0.2 * pp.rep[pool]))]
                new_house = True
    elif succ == "strongest_mage":
        mages = mine[pp.occ[mine] == OCC["mage"]]
        if len(mages):
            pick = mages[np.argmax(pp.power[mages])]
    elif succ == "council":
        rich = mine[np.isin(pp.occ[mine], [OCC["owner"], OCC["merchant"], OCC["landlord"], OCC["technologist"]])]
        pool = rich if len(rich) else mine
        score = np.log1p(np.maximum(pp.wealth[pool], 0)) + 0.5 * pp.rep[pool] + 0.1 * pp.edu[pool]
        pick = pool[np.argmax(score)]
    elif succ == "party":
        party = getattr(st, "party", -1)
        lead = S.orgs[party].leader if party >= 0 else -1
        j = pp.one(lead)
        if j >= 0 and j != pp.one(prev):
            pick = j
        else:
            off = mine[pp.occ[mine] == OCC["official"]]
            pool = off if len(off) else mine
            pick = pool[np.argmax(pp.skill[pool, SK["admin"]] + 0.3 * pp.rep[pool])]
    elif succ == "church":
        cl = mine[(pp.occ[mine] == OCC["clergy"]) & (pp.religion[mine] == st.religion)]
        pool = cl if len(cl) else mine
        pick = pool[np.argmax(pp.skill[pool, SK["faith"]] + 0.3 * pp.rep[pool] + S.age[pool] / 60)]
    elif succ == "strongman":
        gens = [pp.one(g) for g in st.generals]
        gens = [g for g in gens if g >= 0]
        if gens:
            pick = max(gens, key=lambda g: pp.skill[g, SK["martial"]] + pp.rep[g])
        else:
            sol = mine[pp.occ[mine] == OCC["soldier"]]
            pool = sol if len(sol) else mine
            pick = pool[np.argmax(pp.skill[pool, SK["martial"]] + 0.3 * pp.rep[pool])]
    if pick is None or pick < 0:
        if succ == "strongest_mage":
            change_government(S, si, "Monarchy", "No mage remains to rule")
        st.leader = -1
        return -1
    pick = int(pick)
    if prev >= 0 and reason != "start" and int(pp.pid[pick]) != prev:
        # how the last reign ended: in bed, by the sword, or alive and out of office
        cause = S.death_cause.get(int(prev)) or S.peer.get(int(prev), {}).get("c") or "natural"
        alive_still = pp.one(prev) >= 0
        hereditary = succ in ("hereditary", "strongman", "strongest_mage")
        how_end = ("deposed" if not orderly else "retired") if alive_still else \
                  ("natural" if cause in ("natural", "", None) else "killed")
        S.reign_ends.append(dict(year=int(S.year), state=int(si), pid=int(prev), how=how_end, cause=str(cause),
                                 years=int(S.year - getattr(st, "reign_start", S.year)), life=bool(hereditary)))
    st.leader = int(pp.pid[pick])
    st.reign_start = S.year
    if succ == "hereditary":
        nobility.on_accession(S, si, pick, reason, new_house)      # may found a house for a new man
    else:
        nobility.register(S, pick)
        st.regent = -1
    if succ in ("hereditary", "strongman"):
        if st.house != pp.house[pick]:
            if st.house >= 0 and not quiet:
                S.log.change(si, "dynasty", old=st.house, new=int(pp.house[pick]))
            st.house = int(pp.house[pick])
    else:
        st.house = -1
    nobility.accession_name(S, si, pick)
    pp.notable[pick] = True
    pp.rep[pick] += 2
    S.remember(st.leader)
    st.ruler_title = ruler_title(S, st)
    if not quiet:
        S.log.change(si, "ruler", ruler=st.leader, reason=reason, house=int(pp.house[pick]), gov=st.gov,
                     orderly=bool(orderly), prev=int(prev))
        S.log.note("accession", f"{st.ruler_title} {S.name(st.leader)} takes power in {st.name} ({reason}).",
                   state=si, pid=st.leader)
    return pick


def change_government(S, si, gov, reason, leader_row=None, ideology=None):
    st = S.states[si]
    old = st.gov
    st.gov = gov
    g = GOVERNMENTS[gov]
    st.serfdom = g["serfdom"] and st.serfdom if gov != old else st.serfdom
    if not g["serfdom"]:
        st.serfdom = False
    st.schooling = max(st.schooling * 0.6, g["schooling"] * school_norm(S, si))
    st.mage_policy = 2 if g["mage_policy"] == "expel" else 0
    st.persecutes = -1
    S.log.change(si, "government", old=old, new=gov, reason=reason, ideology=ideology)
    S.log.note("government", f"{st.name}: {old} gives way to {gov} ({reason}).", state=si, old=old, new=gov)
    S.refresh_state_arrays()
    if leader_row is not None and leader_row >= 0:
        choose_ruler(S, si, reason, forced=leader_row)
    else:
        choose_ruler(S, si, reason)
    was_lords, is_lords = old in nobility.LORD_GOVS, gov in nobility.LORD_GOVS
    if was_lords and not is_lords:
        nobility.abolish_titles(S, si, seize=(gov == "Commune"), why="revolution")
    if gov == "Commune":
        land_reform(S, si)
        if not was_lords:
            nobility.abolish_titles(S, si, seize=True, why="revolution")


def land_reform(S, si):
    """Communes seize the estates of landlords and the works of owners."""
    pp = S.pp
    mine = realm_people(S, si, 16)
    lords = mine[np.isin(pp.occ[mine], [OCC["landlord"], OCC["owner"]])]
    seized = float(np.maximum(pp.wealth[lords], 0).sum() * 0.8)
    pp.wealth[lords] *= 0.2
    pp.occ[lords] = OCC["idle"]
    pp.griev[lords] += 2.0
    pp.trust[lords] -= 0.8
    S.states[si].cash += seized
    for f in S.firms:
        if f.alive and S.prov_owner[f.prov] == si and f.owner >= 0:
            f.owner = -1
            f.owner_state = si
    S.log.change(si, "policy", policy="land reform", seized=seized)


# ---------------------------------------------------------------------- tick
def tick(S):
    """Every season: how much control each state has over each province."""
    pp, P, w = S.pp, S.P, S.world
    n = w.n_prov
    alive = pp.alive
    emp_state = pp.employer >= 0
    off = alive & (pp.occ == OCC["official"]) & emp_state
    sol = alive & (pp.occ == OCC["soldier"]) & emp_state
    bm = alive & (pp.occ == OCC["battlemage"]) & emp_state
    loy = np.clip(pp.loy_state, 0, 1)
    comp = np.clip(0.4 + pp.skill[:, SK["admin"]] + 0.2 * pp.iq + 0.15 * pp.C, 0.1, 3)
    admin = np.bincount(pp.prov[off], (comp * loy)[off], minlength=n).astype(float)
    # indirect rule: before bureaucracies, states governed through the local great men (the squire
    # as magistrate, the parish priest keeping the registers, the town's patricians)
    owner_p = S.prov_owner[pp.prov]
    state_rel = np.array([s.religion for s in S.states] + [-1])[owner_p]
    local = alive & (pp.occ == OCC["landlord"])
    admin += np.bincount(pp.prov[local], (0.6 * comp * loy)[local], minlength=n)
    priests = alive & (pp.occ == OCC["clergy"]) & (pp.religion == state_rel)
    admin += np.bincount(pp.prov[priests], (0.3 * loy)[priests], minlength=n)
    worthies = alive & pp.notable & ~np.isin(pp.occ, [OCC["official"], OCC["landlord"], OCC["clergy"],
                                                      OCC["bandit"], OCC["soldier"]])
    admin += np.bincount(pp.prov[worthies], (0.25 * comp * loy)[worthies], minlength=n)
    garrison = np.bincount(pp.prov[sol], ((0.5 + pp.skill[:, SK["martial"]]) * loy)[sol], minlength=n).astype(float)
    garrison += np.bincount(pp.prov[bm], (3.0 * loy)[bm], minlength=n)
    pop = np.bincount(pp.prov[alive], minlength=n).astype(float)
    S.pop_prov = pop
    S.garrison = garrison
    need = P["officials_per_capita"] * pop * 1.6 + 0.5
    owner = S.prov_owner
    caps = S.capital_arr[owner]
    info = S.lever_arr("info")[owner]
    qual = np.array([getattr(s, "council_quality", 1.0) for s in S.states] + [1.0])[owner]
    reach = np.exp(-w.T[caps, np.arange(n)] / (P["reach_scale"] * info))
    ctl = np.clip(reach * qual * (admin + 0.4 * garrison) / need, 0, 1)
    ctl[owner < 0] = 0
    ctl[S.held_by >= 0] *= 0.1
    ctl[S.occupier >= 0] *= 0.3
    S.control = ctl
    adult = alive & (S.age >= 16)
    tr = np.bincount(pp.prov[adult], pp.trust[adult], minlength=n) / np.maximum(
        np.bincount(pp.prov[adult], minlength=n), 1)
    # some pay because they are watched, some because they think they should
    S.compliance = np.clip((0.25 + 0.75 * ctl ** 0.7) * (0.55 + 0.45 * np.clip(tr, -1, 1)), 0, 1)
    S.compliance[owner < 0] = 0
    crook = np.bincount(pp.prov[off], np.maximum(0, -pp.H[off]), minlength=n) / np.maximum(
        np.bincount(pp.prov[off], minlength=n), 1)
    S.corrupt = np.clip(0.3 * crook, 0, 0.5)
    band = alive & ((pp.occ == OCC["bandit"]) | (pp.party >= 0) & (pp.active == 3))
    bstr = np.bincount(pp.prov[band], (0.5 + pp.skill[:, SK["martial"]])[band], minlength=n)
    S.bandit_strength = bstr
    S.bandit_risk = np.clip(0.6 * bstr / (bstr + 3 * garrison + 0.04 * ctl * pop + 1), 0, 0.5)
    # states at war or with closed borders make trade dearer
    bc = np.ones((n, n))
    own = S.prov_owner
    diff = own[:, None] != own[None, :]
    bc[diff] = 1.3
    for si, st in enumerate(S.states):
        if st.alive and st.wars:
            mine = own == si
            for e in st.wars:
                theirs = own == e
                bc[np.ix_(mine, theirs)] = 50.0
                bc[np.ix_(theirs, mine)] = 50.0
    S.border_cost = bc
    # food export bans in a famine
    S.export_ban = np.array([S.states[o].grain_ban if o >= 0 else False for o in own])


# ---------------------------------------------------------------------- year
def yearly(S):
    for si, st in enumerate(S.states):
        if not st.alive:
            continue
        if not (S.prov_owner == si).any():
            end_state(S, si, "lost all its lands")
            continue
        st.revenue_last = getattr(st, "revenue_year", 0.0)
        st.revenue_year = 0.0
        if S.pp.one(st.leader) < 0:
            choose_ruler(S, si, "succession")
        finances(S, si)
        policies(S, si)
        public_works(S, si)
        set_targets(S, si)
        pick_council(S, si)
        legitimacy(S, si)
    station(S)


def end_state(S, si, why):
    st = S.states[si]
    if not st.alive:
        return
    st.alive = False
    st.ended = S.year
    st.wars = set()
    for o in S.states:
        o.wars.discard(si)
    S.log.change(si, "end", reason=why)
    S.log.note("fall", f"The {realm_title(st)} is no more ({why}).", state=si)
    pp = S.pp
    emp = pp.alive & (pp.employer == st.id)
    pp.employer[emp] = -1
    pp.occ[emp & np.isin(pp.occ, [OCC["soldier"], OCC["official"], OCC["scholar"]])] = OCC["idle"]


def public_works(S, si):
    """A treasury far beyond its needs builds roads and canals: the money goes to the laborers who
    dig them and the provinces get cheaper transport (turnpikes, canals, later railways)."""
    st = S.states[si]
    rev = max(st.revenue_last, 1.0)
    if st.cash <= 3 * rev:
        return
    spend = 0.15 * (st.cash - 3 * rev)
    pp, w = S.pp, S.world
    provs = np.flatnonzero(S.prov_owner == si)
    work = np.flatnonzero(pp.alive & np.isin(pp.occ, [OCC["laborer"], OCC["idle"], OCC["farmer"]])
                          & (S.prov_owner[pp.prov] == si) & (S.age >= 16))
    if len(provs) == 0 or len(work) == 0:
        return
    st.cash -= spend
    credit_income(S, work, np.full(len(work), spend / len(work)), tax=False)
    gain = min(0.15, spend / (rev * 20))
    w.works[provs] = np.minimum(1.0, w.works[provs] + gain)
    S.transport_dirty = True
    st.works_spent = getattr(st, "works_spent", 0.0) + spend


def finances(S, si):
    """Interest, borrowing limits and, if it comes to that, default."""
    st = S.states[si]
    rev = max(st.revenue_last, 1.0)
    if st.debt <= max(0.5 * rev, 10.0):
        st.unpaid_years = 0        # small debts are simply rolled over
        return
    rate = 0.05 + 0.04 * min(st.debt / rev, 5)
    interest = st.debt * rate
    pp = S.pp
    if st.cash >= interest:
        st.cash -= interest
        holders = [(pp.one(pid), v) for pid, v in st.bonds.items()]
        holders = [(i, v) for i, v in holders if i >= 0]
        tot = sum(v for _, v in st.bonds.items()) or 1.0
        if holders:
            idx = np.array([h[0] for h in holders])
            amt = np.array([interest * h[1] / tot for h in holders])
            credit_income(S, idx, amt, tithe=False)
        # repay some principal from a surplus
        if st.cash > rev * 0.5:
            pay = min(st.debt, st.cash - rev * 0.5)
            st.cash -= pay
            if holders:
                credit_income(S, idx, np.array([pay * h[1] / tot for h in holders]), tax=False, tithe=False)
            st.debt -= pay
            for pid in list(st.bonds):
                st.bonds[pid] *= st.debt / max(st.debt + pay, 1e-9)
    else:
        st.unpaid_years += 1
        st.debt += interest - max(st.cash, 0)
        st.cash = 0
    if interest > 0.6 * rev or st.unpaid_years >= 4:
        default(S, si)


def default(S, si):
    st = S.states[si]
    pp = S.pp
    lost = st.debt
    idx = [pp.one(pid) for pid in st.bonds]
    idx = np.array([i for i in idx if i >= 0], np.int64)
    if len(idx):
        pp.trust[idx] -= 0.6
        pp.griev[idx] += 1.0
        pp.loy_state[idx] -= 0.3
    st.debt = 0.0
    st.bonds = {}
    st.unpaid_years = 0
    st.legitimacy -= 0.15
    st.defaults = getattr(st, "defaults", 0) + 1
    S.log.change(si, "default", amount=lost)
    S.log.note("default", f"{st.name} defaults on {lost:,.0f} crowns of debt; its creditors are ruined.", state=si)
    S.log.count("state default")


def ruler_row(S, st):
    return S.pp.one(st.leader)


def policies(S, si):
    st = S.states[si]
    pp, P, rng = S.pp, S.P, S.rng
    r = ruler_row(S, st)
    A = float(pp.A[r]) if r >= 0 else 0.0
    O = float(pp.O[r]) if r >= 0 else 0.0
    C = float(pp.C[r]) if r >= 0 else 0.0
    amb = float(pp.amb[r]) if r >= 0 else 0.0
    piety = float(pp.piety[r]) if r >= 0 else 0.5
    spend = getattr(st, "spend_last", st.revenue_last)
    # taxes: deficits push them up, unrest and kind rulers push them down
    unrest = getattr(st, "unrest_level", 0.0)
    if st.cash < 0.2 * st.revenue_last or st.debt > st.revenue_last:
        # a king short of money must ask: taxes beyond custom need the consent of the estates
        if nobility.estates(S, si, "war" if st.wars else "debt"):
            st.tax_rate += 0.01 + 0.006 * amb
    elif st.cash > 1.5 * st.revenue_last:
        st.tax_rate -= 0.008
    if unrest > 0.05 and A > 0.3:
        st.tax_rate -= 0.01
    top = 0.40 if st.gov == "Warlord" else 0.30
    st.tax_rate = float(np.clip(st.tax_rate, 0.04, top))
    if st.gov == "Warlord":
        st.tax_rate = max(st.tax_rate, 0.18)
    # serfdom: abolished when the middle classes grow, or from above when a rival out-builds us
    if st.serfdom and st.gov in ("Monarchy", "Theocracy"):
        mine = realm_people(S, si, 16)
        mid = np.isin(pp.occ[mine], [OCC["merchant"], OCC["owner"], OCC["technologist"], OCC["laborer"],
                                     OCC["craftsman"]]).mean() if len(mine) else 0
        firms = np.array([sum(1 for f in S.firms if f.alive and S.prov_owner[f.prov] == j) for j in range(len(S.states))])
        mine_f = firms[si]
        rival = max((j for j in range(len(S.states)) if j != si and S.states[j].alive), key=lambda j: firms[j], default=None)
        threatened = rival is not None and firms[rival] >= 12 and firms[rival] >= 2 * max(mine_f, 1)
        # the lords in council defend the labour services their rents depend on
        lordly = float(np.mean([pp.rank[x] >= 2 for x in pp.idx(np.array(st.council, np.int64)) if x >= 0] or [0.0]))
        if (mid > 0.16 or threatened) and rng.random() < 0.05 * (1 + O) * (1 - 0.7 * lordly):
            st.serfdom = False
            why = f"alarmed by the industry of {S.states[rival].name}" if threatened and mid <= 0.16 else "pressed by the towns"
            S.log.change(si, "policy", policy="serfdom abolished", reason=why)
            S.log.note("reform", f"{st.name} abolishes serfdom ({why}).", state=si)
    # schooling
    norm = school_norm(S, si)
    if st.schooling < GOVERNMENTS[st.gov]["schooling"] * norm:
        st.schooling = min(GOVERNMENTS[st.gov]["schooling"] * norm, st.schooling + 0.005)   # books get cheaper
    if st.gov in ("Monarchy", "Theocracy", "Junta") and O + C > 0.8 and st.cash > st.revenue_last * 0.5:
        st.schooling = min(0.45 * norm, st.schooling + 0.01)
    # rivalry: a realm whose neighbours read and calculate better fears falling behind (Prussia after
    # 1806, France after 1870: 'the schoolmaster won at Sadowa')
    lit = getattr(S, "literacy_by_state", None)
    if lit is not None and si < len(lit) and st.cash > st.revenue_last * 0.3:
        rivals = [lit[j] for j in range(len(S.states)) if j != si and S.states[j].alive and j < len(lit)]
        if rivals and max(rivals) > lit[si] + 0.15:
            cap = (0.2 if st.gov in ("Mage-ruled", "Warlord") else 0.7) * norm
            st.schooling = min(cap, st.schooling + 0.02)
    # religious persecution by zealous rulers
    if st.persecutes < 0 and piety > 0.8 and O < -0.6 and rng.random() < 0.15:
        mine = realm_people(S, si, 16)
        rels = np.bincount(pp.religion[mine], minlength=len(S.religion_names))
        rels[st.religion] = 0
        if rels.max() > 0.05 * len(mine):
            st.persecutes = int(rels.argmax())
            S.log.change(si, "policy", policy="persecution", religion=st.persecutes)
            S.log.note("persecution", f"{st.ruler_title} {S.name(st.leader)} of {st.name} turns on the "
                       f"{S.religion_names[st.persecutes]}.", state=si)
    elif st.persecutes >= 0 and (piety < 0.7 or O > -0.2):
        st.persecutes = -1
    # food export bans when bread is dear
    provs = S.prov_owner == si
    dear = (S.price[provs, GD["food"]] > 1.6 * S.price_ref[provs]).mean() > 0.5 if provs.any() else False
    st.grain_ban = bool(dear and A > -0.2)
    # mage policy for councils: escalate when mages wreck industry
    if GOVERNMENTS[st.gov]["mage_policy"] == "escalate":
        dmg = sum(st.magic_damage[-10:])
        if dmg > 2.0 and st.mage_policy < 2:
            st.mage_policy += 1
            S.log.change(si, "policy", policy="mage " + ["tolerance", "zoning", "expulsion"][st.mage_policy])
            S.log.note("mage policy", f"{st.name} moves to {['tolerate', 'zone', 'expel'][st.mage_policy]} its mages.",
                       state=si)
        elif dmg < 0.3 and st.mage_policy > 0 and len(st.magic_damage) > 25:
            st.mage_policy -= 1
    st.magic_damage.append(getattr(st, "magic_damage_year", 0.0))
    st.magic_damage_year = 0.0


def set_targets(S, si, first=False):
    """How many soldiers, officials and teachers the state can afford."""
    st = S.states[si]
    pp, P = S.pp, S.P
    pop = len(realm_people(S, si, 0))
    if first:
        mine = pp.alive & (pp.employer == st.id)
        st.targets = {"soldier": int((mine & (pp.occ == OCC["soldier"])).sum()),
                      "official": int((mine & (pp.occ == OCC["official"])).sum()),
                      "scholar": int(st.schooling * pop / 150)}
        st.budget_mil = 0.5
        return
    r = ruler_row(S, st)
    amb = float(pp.amb[r]) if r >= 0 else 0.0
    A = float(pp.A[r]) if r >= 0 else 0.0
    threat = min(1.0, getattr(st, "unrest_level", 0.0) * 5 + 0.5 * bool(st.wars) + 0.3 * getattr(st, "rebel_threat", 0))
    m = float(np.clip(0.42 + 0.25 * threat + 0.08 * amb - 0.05 * A, 0.25, 0.8))
    if st.gov in ("Junta", "Warlord"):
        m = max(m, 0.6)
    st.budget_mil = m
    rev = max(st.revenue_last, 1.0)
    usable = rev * (0.95 if st.debt < rev else 0.8)
    usable += max(0.0, st.cash - 1.5 * rev) * 0.15        # a full treasury is spent down, not hoarded
    school = st.schooling * 0.25
    c = S.cpi
    st.targets["soldier"] = int(min(m * usable * (1 - school) / (P["soldier_wage"] * c), 0.06 * pop))
    st.targets["official"] = int(min((1 - m) * usable * (1 - school) * 0.9 / (P["official_wage"] * c), 0.03 * pop))
    st.targets["scholar"] = int(min(school * usable / (P["scholar_wage"] * c), st.schooling * pop / 100))


def pick_council(S, si):
    """Rulers pick advisors and generals: honest rulers on merit, crooked ones from kin and clients."""
    st = S.states[si]
    pp = S.pp
    r = ruler_row(S, st)
    mine = realm_people(S, si, 25)
    if len(mine) == 0:
        return
    note = mine[pp.notable[mine] | np.isin(pp.occ[mine], [OCC["landlord"], OCC["official"], OCC["owner"],
                                                           OCC["clergy"], OCC["mage"]])]
    if len(note) == 0:
        note = mine
    merit = pp.skill[note, SK["admin"]] + 0.3 * pp.iq[note] + 0.2 * pp.C[note]
    honest = float(pp.H[r]) if r >= 0 else 0.0
    if r >= 0 and honest < 0:
        close = (pp.house[note] == pp.house[r]) | (pp.patron[note] == pp.pid[r])
        merit = merit + 2.0 * close
    if nobility.has_lords(st):
        # a king's council is his great lords by right, until the crown is strong enough to prefer
        # 'new men' raised for their ability (Henry VII's lawyers, Louis XIV's robe ministers)
        merit = merit + (1.0 - st.authority) * (1.2 * (pp.rank[note] >= 3) + 0.5 * (pp.rank[note] == 2))
    pick = note[np.argsort(-merit)[:5]]
    st.council = [int(p) for p in pp.pid[pick]]
    real = pp.skill[pick, SK["admin"]] + 0.3 * pp.iq[pick] + 0.2 * pp.C[pick]
    st.council_quality = float(np.clip(0.85 + 0.12 * real.mean(), 0.7, 1.3))
    pp.notable[pick] = True
    sol = mine[(pp.occ[mine] == OCC["soldier"]) & (pp.employer[mine] == st.id)]
    if len(sol):
        score = pp.skill[sol, SK["martial"]] + 0.4 * pp.rep[sol] + 0.02 * S.age[sol]
        if nobility.has_lords(st):             # commands went to men of birth
            score = score + (1.0 - st.authority) * 0.8 * pp.noble[sol]
        gens = sol[np.argsort(-score)[:3]]
        st.generals = [int(p) for p in pp.pid[gens]]
        pp.notable[gens] = True
        for g in gens:
            S.remember(int(pp.pid[g]))
        # each soldier serves under the nearest general: the chain of loyalty a coup can use
        allsol = np.flatnonzero(pp.alive & (pp.occ == OCC["soldier"]) & (pp.employer == st.id))
        if len(allsol):
            gi = gens[np.arange(len(allsol)) % len(gens)]
            pp.patron[allsol] = pp.pid[gi]


def legitimacy(S, si):
    st = S.states[si]
    pp = S.pp
    mine = realm_people(S, si, 16)
    if len(mine) == 0:
        return
    wt = 1 + 3 * pp.notable[mine]
    st.legitimacy = float(np.average(np.clip(pp.trust[mine], -1, 1), weights=wt))
    if st.regent >= 0:
        st.legitimacy -= 0.12            # a child on the throne: everyone waits to see who really rules
    st.pop_last = len(mine)


def station(S):
    """Spread each state's officials by population and its soldiers by population and danger."""
    pp, w, rng = S.pp, S.world, S.rng
    n = w.n_prov
    pop = np.bincount(pp.prov[pp.alive], minlength=n).astype(float)
    danger = getattr(S, "unrest_prov", np.zeros(n)) + S.bandit_risk * 2 + (S.held_by >= 0) * 3
    for si, st in enumerate(S.states):
        if not st.alive:
            continue
        provs = np.flatnonzero(S.prov_owner == si)
        if len(provs) == 0:
            continue
        for occ, weight, field_share in (("official", pop[provs], 0.0),
                                         ("soldier", pop[provs] * (1 + danger[provs]), 0.4)):
            staff = np.flatnonzero(pp.alive & (pp.occ == OCC[occ]) & (pp.employer == st.id) & (pp.party < 0)
                                   & (pp.levy < 0))
            if len(staff) == 0:
                continue
            k_field = int(len(staff) * field_share)
            wt = weight / max(weight.sum(), 1e-9)
            k = len(staff) - k_field
            counts = np.floor(wt * k).astype(int)
            rem = k - counts.sum()
            if rem > 0:
                order = np.argsort(-(wt * k - counts))
                np.add.at(counts, order[np.arange(rem) % len(order)], 1)
            dest = np.concatenate([np.repeat(provs, counts), np.full(k_field, st.capital)])
            rng.shuffle(staff)
            pp.prov[staff] = dest
            cx, cy = np.divmod(w.prov_capital[dest], w.H)
            pp.x[staff], pp.y[staff] = cx, cy
