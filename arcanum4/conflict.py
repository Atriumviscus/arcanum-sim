"""Armed conflict: rebel bands, revolutions, coups, secessions, warlords and wars.

The common rule is "who holds the guns". A regime falls only when the armed people willing to
fight for a challenger outmatch the armed people still willing to fight for it, in the capital.
Soldiers obey or defect one by one, according to their pay, grievance, faith and patron.

Battles follow Lanchester's square law in spirit: each side's losses each season scale with the
other side's strength, so numbers compound. Mages add great power, and near strong mages guns
misfire (magic destabilizes technology), which is why massed rifles fear archmages."""

import numpy as np

from . import names
from .config import GOVERNMENTS, ID, IDEOLOGY_GOVERNMENT, OCC, SK
from .demography import kill
from .orgs import Band, State
from .politics import change_government, choose_ruler, end_state, realm_title

ARMED = 3


def tick(S):
    recruit(S)
    deploy(S)
    fight(S)
    uprisings(S)
    seizures(S)
    war_tick(S)


def yearly(S):
    secessions(S)
    rebellions(S)
    coups(S)
    mage_coups(S)
    collapses(S)
    warlords(S)
    wars(S)
    cleanup(S)


# ------------------------------------------------------------ helpers
def fighters(S, band_id):
    pp = S.pp
    return np.flatnonzero(pp.alive & (pp.party == band_id) & (pp.active == ARMED))


def loyal_soldiers(S, si, prov=None):
    pp = S.pp
    m = pp.alive & (pp.employer == S.states[si].id) & np.isin(pp.occ, [OCC["soldier"], OCC["battlemage"]]) \
        & (pp.active != ARMED)
    if prov is not None:
        m &= pp.prov == prov
    return np.flatnonzero(m)


def motivation(S, idx):
    pp = S.pp
    return np.clip(pp.griev[idx] / 2.5, 0, 1.5) + 0.8 * np.clip(pp.anger[idx], 0, 2)


def strength(S, idx, lever_state):
    """Fighting strength of a group, and the magic it carries."""
    pp = S.pp
    if len(idx) == 0:
        return 0.0, 0.0
    q = (0.5 + pp.skill[idx, SK["martial"]]).sum()
    mil = S.lever_arr("military")[lever_state] if lever_state is not None else 1.0
    magic = float(pp.power[idx][np.isin(pp.occ[idx], [OCC["mage"], OCC["apprentice"], OCC["battlemage"]])].sum())
    return float(q * mil), magic


def battle(S, p, A, B, a_state, b_state, label, org=-1):
    """One season of fighting in province p between groups A and B (row indices).
    Returns (losses A, losses B, A broke, B broke)."""
    pp, rng = S.pp, S.rng
    if len(A) == 0 or len(B) == 0:
        return 0, 0, len(A) == 0, len(B) == 0
    ea, ma = strength(S, A, a_state)
    eb, mb = strength(S, B, b_state)
    fa = S.lever_arr("firearms")[a_state] if a_state is not None else 1.0
    fb = S.lever_arr("firearms")[b_state] if b_state is not None else 1.0
    res_a = S.lever_arr("magic_resistance")[a_state] if a_state is not None else 1.0
    res_b = S.lever_arr("magic_resistance")[b_state] if b_state is not None else 1.0
    # guns misfire near enemy mages; the more a side relies on firearms the more it suffers
    ea_eff = ea * fa / (1 + 0.06 * mb * fa / res_a) + 8 * ma
    eb_eff = eb * fb / (1 + 0.06 * ma * fb / res_b) + 8 * mb
    k = 0.055
    la = int(min(len(A), rng.poisson(k * eb_eff)))
    lb = int(min(len(B), rng.poisson(k * ea_eff)))
    # mages are hard to kill; take the losses from the ordinary fighters first
    def pick(group, k_):
        if k_ <= 0:
            return group[:0]
        w = np.where(np.isin(pp.occ[group], [OCC["mage"]]), 0.15, 1.0)
        return rng.choice(group, min(k_, len(group)), replace=False, p=w / w.sum())
    da = pick(A, la)
    db = pick(B, lb)
    kill(S, da, cause="battle")
    kill(S, db, cause="battle")
    broke_a = la > 0.22 * len(A) * (0.6 + 0.6 * np.mean(np.clip(pp.loy_state[A], 0, 1)))
    broke_b = lb > 0.22 * len(B) * (0.6 + 0.4 * np.mean(np.clip(pp.loy_patron[B] + 0.3, 0, 1)))
    if ea_eff > 2.5 * eb_eff:
        broke_b = True
    if eb_eff > 2.5 * ea_eff:
        broke_a = True
    S.log.act("battle", p, n=len(A) + len(B), deaths=la + lb, org=org)
    S.battle_deaths += la + lb
    return la, lb, broke_a, broke_b


# ------------------------------------------------------------ rebels
def recruit(S):
    """Armed bands draw in the angry and the loyal clients of their leaders."""
    pp, rng = S.pp, S.rng
    a = S.age
    for b in S.bands:
        if not b.alive or b.goal == "loot" or b.goal == "revolution" and not getattr(b, "armed", False):
            continue
        provs = set(b.held) | {b.prov}
        mask = pp.alive & (a >= 16) & (a < 50) & np.isin(pp.prov, list(provs)) & (pp.active != ARMED) \
            & ~np.isin(pp.occ, [OCC["soldier"], OCC["official"]]) & ((pp.party < 0) | (pp.party == b.id))
        cand = np.flatnonzero(mask)
        if len(cand) == 0:
            continue
        mot = motivation(S, cand)
        lead = pp.one(b.leader)
        client = pp.patron[cand] == b.leader
        fit = mot + 0.8 * client * pp.loy_patron[cand] + 0.3 * ~pp.female[cand] - 0.6 * pp.fear[cand]
        if b.ideology != "none":
            fit += 0.6 * (pp.ideology[cand] == ID.get(b.ideology, 0))
        if getattr(b, "religion", -1) >= 0:
            fit += 0.5 * (pp.religion[cand] == b.religion) - 0.5 * (pp.religion[cand] != b.religion)
        p = np.clip(0.04 * (fit - 0.8), 0, 0.15)
        join = cand[rng.random(len(cand)) < p]
        pp.party[join] = b.id
        pp.active[join] = ARMED
        n = len(fighters(S, b.id))
        b.peak = max(b.peak, n)


def deploy(S):
    """States march their field armies to where rebels hold ground or the front is."""
    pp, w = S.pp, S.world
    for si, st in enumerate(S.states):
        if not st.alive:
            continue
        targets = [p for p in np.flatnonzero((S.prov_owner == si) & (S.held_by >= 0))]
        if not targets:
            continue
        field = np.flatnonzero(pp.alive & (pp.employer == st.id) & (pp.occ == OCC["soldier"])
                               & (pp.prov == st.capital) & (pp.active != ARMED))
        if len(field) < 5:
            continue
        # strongest enemy presence first
        tgt = max(targets, key=lambda p: len(fighters(S, int(S.held_by[p]))) if S.held_by[p] >= 0 else 0)
        go = field[: int(len(field) * 0.5)]
        pp.prov[go] = tgt
        pp.x[go], pp.y[go] = divmod(int(w.prov_capital[tgt]), w.H)


def fight(S):
    pp = S.pp
    for b in S.bands:
        if not b.alive or b.goal == "loot":
            continue
        fs = fighters(S, b.id)
        if len(fs) == 0:
            if S.tick - b.started_tick > 4 and b.goal != "revolution":
                dissolve(S, b, "dwindled")
            continue
        provs = np.unique(pp.prov[fs])
        for p in provs:
            si = S.prov_owner[p]
            mine = fs[pp.prov[fs] == p]
            if si < 0:
                take_province(S, b, int(p))
                continue
            sol = loyal_soldiers(S, si, p)
            if len(sol) == 0:
                if len(mine) >= 4:
                    take_province(S, b, int(p))
                continue
            la, lb, ba, bb = battle(S, int(p), sol, mine, si, si, "rebellion", org=b.id)
            if bb:
                rout(S, b, mine, int(p))
            elif ba:
                take_province(S, b, int(p))
        # rebels who aren't paid or winning drift home
        fs = fighters(S, b.id)
        if len(fs):
            pay = min(b.cash, len(fs) * 1.2 / S.TPY)
            b.cash -= pay
            if pay > 0:
                np.add.at(pp.wealth, fs, pay / len(fs))
            paid = pay / max(len(fs) * 1.2 / S.TPY, 1e-9)
            drift = fs[S.rng.random(len(fs)) < 0.04 * (1 - paid) + 0.01]
            pp.active[drift] = 0
            pp.party[drift] = -1
        # held provinces feed the band
        for p in list(b.held):
            if S.held_by[p] != b.id:
                b.held.discard(p)
                continue
            m = np.flatnonzero(pp.alive & (pp.prov == p) & (pp.wealth > 1))
            take = pp.wealth[m] * 0.03
            pp.wealth[m] -= take
            pp.griev[m] += 0.02
            b.cash += float(take.sum())


def take_province(S, b, p):
    if S.held_by[p] == b.id:
        return
    S.held_by[p] = b.id
    b.held.add(p)
    b.held_since[p] = S.tick
    S.log.act("seizure", p, n=len(fighters(S, b.id)), org=b.id)


def rout(S, b, mine, p):
    pp = S.pp
    pp.active[mine] = 0
    if S.held_by[p] == b.id:
        S.held_by[p] = -1
        b.held.discard(p)
    survivors = fighters(S, b.id)
    if len(survivors) < 3:
        dissolve(S, b, "crushed")


def dissolve(S, b, how):
    pp = S.pp
    if not b.alive:
        return
    b.alive = False
    b.ended = S.year
    b.outcome = how
    m = np.flatnonzero(pp.party == b.id)
    pp.active[m] = 0
    pp.party[m] = -1
    pp.fear[m] += 0.5
    for p in list(b.held):
        if S.held_by[p] == b.id:
            S.held_by[p] = -1
    b.held = set()
    lead = pp.one(b.leader)
    if how == "crushed" and lead >= 0 and S.rng.random() < 0.7:
        kill(S, np.array([lead]), cause="execution")
        S.log.note("execution", f"{S.name(b.leader)}, leader of {b.name}, is executed.", org=b.id)


def uprisings(S):
    """Movements call their people into the streets of the capital when the moment looks right."""
    pp, rng = S.pp, S.rng
    for b in S.bands:
        if not b.alive or b.goal != "revolution" or getattr(b, "armed", False):
            continue
        si = b.target
        if si < 0 or si >= len(S.states) or not S.states[si].alive:
            dissolve(S, b, "irrelevant")
            continue
        st = S.states[si]
        cap = st.capital
        members = np.flatnonzero(pp.alive & (pp.party == b.id))
        if len(members) < 10:
            continue
        mine_p = S.prov_owner == si
        if not mine_p.any():
            continue
        unrest = S.unrest_prov[cap] + 0.5 * S.unrest_prov[mine_p].mean()
        lead = pp.one(b.leader)
        boldness = 0.5 + (0.3 * pp.amb[lead] + 0.2 * pp.X[lead] if lead >= 0 else 0)
        loyal = loyal_soldiers(S, si, cap)
        es, _ = strength(S, loyal, si)
        guess = len(members) * 0.6 + S.pop_prov[cap] * min(unrest, 1) * 0.1
        repressed = getattr(st, "repression_memory", 0.0)
        if unrest < 0.15 and repressed < 0.6:
            continue
        if guess * boldness < es * 0.8 or rng.random() > 0.3:
            # under heavy repression a movement may take to the hills instead
            if repressed > 0.8 and len(members) > 40 and rng.random() < 0.08:
                b.armed = True
                periph = [p for p in np.flatnonzero(S.prov_owner == si) if S.control[p] < 0.4]
                if periph:
                    b.prov = int(rng.choice(periph))
                S.log.note("insurgency", f"{b.name} takes up arms in {S.world.prov_names[b.prov]}.", org=b.id, state=si)
            continue
        # the uprising: members and the restless of the capital, and soldiers who cross over
        here = np.flatnonzero(pp.alive & (pp.prov == cap) & (S.age >= 16) & (S.age < 60)
                              & ~np.isin(pp.occ, [OCC["soldier"], OCC["official"]]))
        mot = motivation(S, here)
        join = here[(pp.party[here] == b.id) | (mot > 1.1) & (rng.random(len(here)) < 0.4)]
        pp.party[join] = b.id
        pp.active[join] = ARMED
        k = ID.get(b.ideology, 0)
        sol = loyal
        z = 4 * (pp.loy_state[sol] - 0.4) - 1.2 * np.clip(pp.griev[sol] / 2.5, 0, 1.5) - 1.5 * (pp.ideology[sol] == k)
        defect = sol[rng.random(len(sol)) > 1 / (1 + np.exp(-z))]
        pp.party[defect] = b.id
        pp.active[defect] = ARMED
        b.armed = True
        b.uprising_tick = S.tick
        S.log.act("uprising", int(cap), n=len(join) + len(defect), org=b.id)
        if len(defect):
            S.log.act("mutiny", int(cap), n=len(defect), org=b.id)


def seizures(S):
    """A band that holds the capital takes the state."""
    for b in S.bands:
        if not b.alive or b.goal == "loot":
            continue
        si = b.target
        if si < 0 or si >= len(S.states):
            continue
        st = S.states[si]
        if not st.alive or S.held_by[st.capital] != b.id:
            continue
        take_state(S, b, si)


def take_state(S, b, si):
    pp = S.pp
    st = S.states[si]
    lead = pp.one(b.leader)
    old_gov, old_ruler = st.gov, st.leader
    st.past_houses = getattr(st, "past_houses", set()) | ({st.house} if st.house >= 0 else set())
    if b.goal == "revolution":
        gov = IDEOLOGY_GOVERNMENT.get(b.ideology, "Council")
        change_government(S, si, gov, f"revolution led by {b.name}", leader_row=lead, ideology=b.ideology)
        if gov == "Commune":
            st.party = b.id
    elif b.goal == "mage_coup":
        change_government(S, si, "Mage-ruled", "the mages seize power", leader_row=lead)
    elif getattr(b, "claim", "") == "restoration":
        if st.gov != "Monarchy":
            change_government(S, si, "Monarchy", "restoration", leader_row=lead)
        else:
            choose_ruler(S, si, f"{b.name} takes the capital", forced=lead)
            st.house = int(pp.house[lead]) if lead >= 0 else st.house
    else:
        soldier = lead >= 0 and pp.occ[lead] in (OCC["soldier"], OCC["bandit"])
        if st.gov in ("Monarchy", "Theocracy") and not soldier:
            choose_ruler(S, si, f"{b.name} takes the capital", forced=lead)
            if lead >= 0:
                st.house = int(pp.house[lead])
        else:
            change_government(S, si, "Junta" if soldier else "Warlord", f"{b.name} takes the capital",
                              leader_row=lead)
    S.log.act("seizure", st.capital, n=len(fighters(S, b.id)), org=b.id)
    S.log.change(si, "seizure", band=b.id, goal=b.goal, ideology=b.ideology, old_gov=old_gov,
                 old_ruler=old_ruler, new_gov=st.gov)
    # the victors become the new army; the old ruler, if alive, flees or dies
    fs = fighters(S, b.id)
    pp.occ[fs] = OCC["soldier"]
    pp.employer[fs] = st.id
    pp.active[fs] = 0
    pp.party[pp.party == b.id] = -1
    pp.loy_state[fs] = 0.8
    r = pp.one(old_ruler)
    if r >= 0 and S.rng.random() < 0.6:
        kill(S, np.array([r]), cause="execution")
    for p in list(b.held):
        if S.held_by[p] == b.id:
            S.held_by[p] = -1
    b.alive = False
    b.ended = S.year
    b.outcome = "took power"


def secessions(S):
    """Bands that have held their own provinces for long enough become states."""
    pp = S.pp
    for b in S.bands:
        if not b.alive or b.goal not in ("secede", "warlord") or not b.held:
            continue
        held = [p for p in b.held if S.held_by[p] == b.id and S.tick - b.held_since.get(p, S.tick) >= 2 * S.TPY]
        if not held:
            continue
        old = S.prov_owner[held[0]]
        lead = pp.one(b.leader)
        if lead < 0:
            continue
        gov = {"secede": "Theocracy" if b.ideology == "zealot" else "Monarchy", "warlord": "Warlord"}[b.goal]
        cap = max(held, key=lambda p: S.pop_prov[p])
        new = S.add_org(State, kind="state", name=names.place_name(S.P["seed"], ("realm", len(S.states) + 1000)),
                        gov=gov, capital=int(cap), religion=int(pp.religion[lead]), tax_rate=0.12,
                        serfdom=False, schooling=GOVERNMENTS[gov]["schooling"], cash=b.cash,
                        color=tuple(S.rng.uniform(0.2, 0.85, 3)),
                        lineage=f"broke away from {S.states[old].name}" if old >= 0 else "rose from the chaos")
        new.mage_policy = 2 if GOVERNMENTS[gov]["mage_policy"] == "expel" else 0
        if old >= 0:
            from . import tech
            tech.new_state(S, new, parent=S.states[old])
        si = len(S.states) - 1
        for p in held:
            S.prov_owner[p] = si
            S.held_by[p] = -1
        S.refresh_state_arrays()
        choose_ruler(S, si, "independence", forced=lead)
        new.house = int(pp.house[lead])
        fs = fighters(S, b.id)
        pp.occ[fs] = OCC["soldier"]
        pp.employer[fs] = new.id
        pp.active[fs] = 0
        pp.party[pp.party == b.id] = -1
        new.targets = {"soldier": len(fs), "official": int(0.01 * S.pop_prov[held].sum()), "scholar": 0}
        b.alive = False
        b.ended = S.year
        b.outcome = "independence"
        S.log.change(si, "new_state", parent=int(old), provinces=[int(p) for p in held], band=b.id, gov=gov)
        S.log.note("secession", f"{new.name} breaks away from {S.states[old].name if old >= 0 else 'anarchy'} "
                   f"under {S.name(new.leader)} ({gov}).", state=si)
        if old >= 0:
            S.states[old].lost_to = getattr(S.states[old], "lost_to", {}) | {si: S.year}


def rebellions(S):
    """In restless, poorly held provinces, ambitious people with grievances of their own may take up
    arms, if they think enough will follow them against the force that will come."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    a = S.age
    adult = pp.alive & (a >= 16)
    busy = set()
    for b in S.bands:
        if b.alive and b.goal != "loot":
            busy |= set(b.held) | {b.prov}
    for p in range(w.n_prov):
        si = S.prov_owner[p]
        if si < 0 or p in busy:
            continue
        st = S.states[si]
        here = np.flatnonzero(adult & (pp.prov == p))
        if len(here) < 20:
            continue
        g = pp.griev[here].mean()
        if S.unrest_prov[p] < 0.4 and not (S.control[p] < 0.25 and g > 1.5):
            continue
        cand = here[(pp.amb[here] > 0.3) & (pp.trust[here] < 0.15) & (pp.notable[here] | (pp.rep[here] > 0.5)
                                                                         | (pp.occ[here] == OCC["landlord"]))]
        cand = cand[~np.isin(pp.pid[cand], [st.leader] + st.council)]
        if len(cand) == 0:
            continue
        clients = np.bincount(np.maximum(pp.idx(pp.patron[here]), 0), minlength=pp.n)
        score = pp.amb[cand] + 0.5 * pp.rep[cand] + 0.3 * pp.skill[cand, SK["martial"]] + 0.02 * clients[cand] - pp.trust[cand]
        lead = cand[np.argmax(score)]
        mot = motivation(S, here)
        support = (mot > 1.1).sum() * 0.4 + (clients[lead]) * 0.6
        oppo = len(loyal_soldiers(S, si, p)) + 0.3 * len(loyal_soldiers(S, si, st.capital)) * np.exp(-w.T[st.capital, p] / 40)
        caution = P["rebellion_caution"] * (1 + 0.3 * pp.E[lead] + 0.2 * pp.C[lead] - 0.3 * pp.amb[lead])
        if support * (0.6 + 0.3 * pp.skill[lead, SK["martial"]]) <= oppo * max(caution, 0.3):
            continue
        past = getattr(st, "past_houses", set())
        far = w.T[st.capital, p] > 28
        loc_rel = np.bincount(pp.religion[here]).argmax()
        if pp.house[lead] in past:
            goal, claim = "seize", "restoration"
        elif loc_rel != st.religion and pp.religion[lead] == loc_rel:
            goal, claim = "secede", "faith"
        elif far and pp.trust[here].mean() < 0:
            goal, claim = "secede", "home rule"
        elif pp.occ[lead] in (OCC["bandit"], OCC["landlord"]) and S.control[p] < 0.25:
            goal, claim = "warlord", "lordship"
        else:
            goal, claim = "seize", "the throne"
        lname = S.name(int(pp.pid[lead]))
        b = S.add_org(Band, kind="band", name=f"{lname.split()[-1]}'s rising", goal=goal, prov=int(p), target=si,
                      leader=int(pp.pid[lead]), claim=claim,
                      ideology="zealot" if claim == "faith" else "none")
        b.religion = int(pp.religion[lead]) if claim == "faith" else -1
        b.started_tick = S.tick
        b.cash = float(pp.wealth[lead]) * 0.5
        pp.wealth[lead] *= 0.5
        S.remember(b.leader)
        first = here[(mot > 0.9) | (pp.patron[here] == pp.pid[lead])]
        first = first[(a[first] < 50) & ~np.isin(pp.occ[first], [OCC["soldier"], OCC["official"]])]
        first = np.concatenate([[lead], first[: int(support)]])
        pp.party[first] = b.id
        pp.active[first] = ARMED
        S.log.act("uprising", p, n=len(first), org=b.id, actor=int(pp.pid[lead]))
        S.log.note("rising", f"{lname} raises {len(first)} in {w.prov_names[p]}, claiming {claim}.", org=b.id, state=si)
        busy.add(p)


def coups(S):
    """Generals with ambition, thin loyalty and soldiers loyal to them rather than the state."""
    pp, rng = S.pp, S.rng
    for si, st in enumerate(S.states):
        if not st.alive or st.legitimacy > 0.2:
            continue
        for gpid in list(st.generals):
            g = pp.one(gpid)
            if gpid == st.leader:               # a junta's own chief can't overthrow himself
                continue
            if g < 0 or pp.amb[g] < 0.6 or pp.loy_state[g] > 0.35:
                continue
            sol = loyal_soldiers(S, si)
            mine = sol[(pp.patron[sol] == gpid) & (pp.loy_patron[sol] + 0.2 > pp.loy_state[sol])]
            rest = np.setdiff1d(sol[pp.prov[sol] == st.capital], mine)
            if len(mine) < 1.2 * len(rest) or rng.random() > 0.5:
                continue
            S.log.act("coup", st.capital, n=len(mine), actor=gpid)
            S.coups += 1
            if st.gov == "Junta":
                choose_ruler(S, si, f"coup by General {S.name(gpid)}", forced=g)
                st.house = int(pp.house[g])
            else:
                change_government(S, si, "Junta", f"coup by General {S.name(gpid)}", leader_row=g)
            S.log.change(si, "coup", general=gpid)
            break


def mage_coups(S):
    """Persecuted mages strike when their combined power outweighs the soldiers in the capital."""
    pp, rng = S.pp, S.rng
    for si, st in enumerate(S.states):
        if not st.alive or st.gov == "Mage-ruled" or st.mage_policy < 1:
            continue
        mine = np.flatnonzero(pp.alive & (S.prov_owner[pp.prov] == si) & (pp.occ == OCC["mage"]) & ~pp.court)
        if len(mine) == 0:
            continue
        power = float(pp.power[mine].sum()) * 10
        force, _ = strength(S, loyal_soldiers(S, si, st.capital), si)
        lead = mine[np.argmax(pp.power[mine])]
        if power < 1.3 * force or pp.amb[lead] < 0.3 or rng.random() > 0.4:
            continue
        b = S.add_org(Band, kind="band", name=f"the conclave of {S.name(int(pp.pid[lead]))}", goal="mage_coup",
                      prov=int(st.capital), target=si, leader=int(pp.pid[lead]))
        b.started_tick = S.tick
        S.remember(b.leader)
        pp.party[mine] = b.id
        pp.active[mine] = ARMED
        x, y = divmod(int(S.world.prov_capital[st.capital]), S.world.H)
        pp.prov[mine] = st.capital
        pp.x[mine], pp.y[mine] = x, y
        S.log.act("coup", st.capital, n=len(mine), org=b.id, actor=b.leader)


def collapses(S):
    """A state with no money, no loyal army and no reach falls apart."""
    pp = S.pp
    for si, st in enumerate(S.states):
        if not st.alive:
            continue
        provs = np.flatnonzero(S.prov_owner == si)
        if len(provs) == 0:
            continue
        sol = loyal_soldiers(S, si)
        mean_ctl = S.control[provs].mean()
        broke = st.cash <= 0 and st.arrears > 0.6
        if not (broke and len(sol) < 0.3 * max(st.targets.get("soldier", 1), 1) and mean_ctl < 0.12):
            continue
        keep = set([st.capital]) | set(np.unique(pp.prov[sol]).tolist())
        lost = [p for p in provs if p not in keep]
        if not lost:
            continue
        for p in lost:
            S.prov_owner[p] = -1
        S.log.change(si, "collapse", provinces=[int(p) for p in lost])
        S.log.note("collapse", f"The {realm_title(st)} collapses; {len(lost)} provinces slip out of its hands.", state=si)
        S.refresh_state_arrays()


def warlords(S):
    """Where no state rules, strongmen with followers take over. Those who last turn into dynasties."""
    pp, rng, w = S.pp, S.rng, S.world
    for p in np.flatnonzero(S.prov_owner < 0):
        here = np.flatnonzero(pp.alive & (pp.prov == p) & (S.age >= 20))
        if len(here) < 10:
            continue
        clients = np.bincount(np.maximum(pp.idx(pp.patron[here]), 0), minlength=pp.n)
        armed = np.isin(pp.occ[here], [OCC["bandit"], OCC["soldier"], OCC["landlord"]])
        score = clients[here] * 0.3 + pp.skill[here, SK["martial"]] + pp.amb[here] + armed + 0.5 * pp.rep[here]
        lead = here[np.argmax(score)]
        if score.max() < 2.0:
            # a neighbor may simply annex it
            for q in w.prov_adj[p]:
                o = S.prov_owner[q]
                if o >= 0 and rng.random() < 0.3:
                    S.prov_owner[p] = o
                    S.log.change(int(o), "annex", province=int(p))
                    break
            continue
        st = S.add_org(State, kind="state", name=names.place_name(S.P["seed"], ("realm", len(S.states) + 2000)),
                       gov="Warlord", capital=int(p), religion=int(pp.religion[lead]), tax_rate=0.2,
                       serfdom=False, schooling=0.0, cash=float(pp.wealth[lead]) * 0.5,
                       color=tuple(rng.uniform(0.2, 0.85, 3)), lineage="rose from the chaos")
        si = len(S.states) - 1
        S.prov_owner[p] = si
        S.refresh_state_arrays()
        choose_ruler(S, si, "seizes the land", forced=lead)
        st.house = int(pp.house[lead])
        followers = here[(pp.patron[here] == pp.pid[lead]) & ~pp.female[here] & (S.age[here] < 50)]
        pp.occ[followers] = OCC["soldier"]
        pp.employer[followers] = st.id
        st.targets = {"soldier": len(followers), "official": 2, "scholar": 0}
        S.log.change(si, "new_state", parent=-1, provinces=[int(p)], gov="Warlord")
        S.log.note("warlord", f"{S.name(st.leader)} makes himself master of {w.prov_names[p]}.", state=si)
    # stationary bandits: warlords who last settle into crowns
    for si, st in enumerate(S.states):
        if st.alive and st.gov == "Warlord" and S.year - st.founded >= 15:
            r = pp.one(st.leader)
            if r >= 0 and pp.C[r] > -0.3 and rng.random() < 0.15:
                change_government(S, si, "Monarchy", "the warlord's house takes a crown", leader_row=r)


# ------------------------------------------------------------ wars
def state_strength(S, si):
    e, m = strength(S, loyal_soldiers(S, si), si)
    return e + 8 * m


def wars(S):
    """Rulers weigh motive (ambition, rich border lands, faith, revenge) against the odds."""
    pp, rng, w = S.pp, S.rng, S.world
    alive = [i for i, s in enumerate(S.states) if s.alive]
    strength_of = {i: state_strength(S, i) for i in alive}
    for si in alive:
        st = S.states[si]
        # peace when someone is exhausted
        for e in list(st.wars):
            ex = st.exhaustion.get(e, 0)
            if ex > 1.0 or not S.states[e].alive or rng.random() < 0.05:
                make_peace(S, si, e)
        if st.wars or st.cash < 0.3 * getattr(st, "revenue_last", 1):
            continue
        r = pp.one(st.leader)
        if r < 0:
            continue
        mine = set(np.flatnonzero(S.prov_owner == si).tolist())
        neigh = set()
        for p in mine:
            for q in w.prov_adj[p]:
                o = S.prov_owner[q]
                if o >= 0 and o != si:
                    neigh.add(int(o))
        for e in neigh:
            if e in st.wars:
                continue
            border = [q for p in mine for q in w.prov_adj[p] if S.prov_owner[q] == e]
            rich = sum(w.dep_init[d] / 300 for d in np.flatnonzero(np.isin(w.dep_prov, border) & w.dep_known))
            faith = 0.4 * (S.states[e].religion != st.religion) * pp.piety[r]
            revenge = 0.6 * (si in getattr(S.states[e], "lost_to", {}) or e in getattr(st, "lost_to", {}))
            motive = 0.5 * pp.amb[r] + 0.3 * min(rich, 2) + faith + revenge - 0.3 * pp.A[r]
            odds = strength_of[si] / max(strength_of.get(e, 1), 1)
            if motive > 0.7 and odds > 1.4 and rng.random() < 0.25:
                declare_war(S, si, e, motive)
                break


def declare_war(S, a, b, motive):
    A, B = S.states[a], S.states[b]
    A.wars.add(b)
    B.wars.add(a)
    A.exhaustion[b] = 0.0
    B.exhaustion[a] = 0.0
    A.war_start = B.war_start = S.year
    S.log.change(a, "war", enemy=b)
    S.log.note("war", f"{A.name} declares war on {B.name}.", state=a, enemy=b)
    S.wars_declared += 1


def make_peace(S, a, b):
    A, B = S.states[a], S.states[b]
    A.wars.discard(b)
    B.wars.discard(a)
    gained = {a: [], b: []}
    for p in np.flatnonzero(S.occupier >= 0):
        occ, own = S.occupier[p], S.prov_owner[p]
        if {occ, own} == {a, b}:
            if S.tick - S.occupied_since.get(int(p), S.tick) >= S.TPY:
                S.prov_owner[p] = occ
                gained[int(occ)].append(int(p))
            S.occupier[p] = -1
    for winner, provs in gained.items():
        if provs:
            loser = b if winner == a else a
            S.states[loser].lost_to = getattr(S.states[loser], "lost_to", {}) | {winner: S.year}
            S.log.change(winner, "border", gained=provs, from_state=loser)
    S.log.change(a, "peace", enemy=b, gained_a=gained[a], gained_b=gained[b])
    txt = ", ".join(f"{S.states[k].name} takes {len(v)} province{'s' if len(v) != 1 else ''}"
                    for k, v in gained.items() if v) or "no lands change hands"
    S.log.note("peace", f"Peace between {A.name} and {B.name}: {txt}.", state=a, enemy=b)
    S.refresh_state_arrays()


def war_tick(S):
    pp, rng, w = S.pp, S.rng, S.world
    for a, A in enumerate(S.states):
        if not A.alive or not A.wars:
            continue
        for b in list(A.wars):
            if a > b and a in S.states[b].wars:
                pass
            B = S.states[b]
            if not B.alive:
                continue
            mine = np.flatnonzero(S.prov_owner == a)
            front = [q for p in mine for q in w.prov_adj[p] if S.prov_owner[q] == b and S.occupier[q] < 0]
            if not front:
                continue
            field = np.flatnonzero(pp.alive & (pp.employer == A.id) & np.isin(pp.occ, [OCC["soldier"], OCC["battlemage"]])
                                   & (pp.prov == A.capital) & (pp.active != ARMED))
            if len(field) < 5 or rng.random() < 0.4:
                A.exhaustion[b] = A.exhaustion.get(b, 0) + 0.02
                continue
            tgt = int(min(front, key=lambda q: len(loyal_soldiers(S, b, q))))
            go = field[: max(5, int(len(field) * 0.6))]
            pp.prov[go] = tgt
            pp.x[go], pp.y[go] = divmod(int(w.prov_capital[tgt]), w.H)
            dfd = loyal_soldiers(S, b, tgt)
            reserve = loyal_soldiers(S, b, B.capital)
            if len(reserve):
                send = reserve[: int(len(reserve) * 0.4)]
                pp.prov[send] = tgt
                pp.x[send], pp.y[send] = divmod(int(w.prov_capital[tgt]), w.H)
                dfd = np.concatenate([dfd, send])
            la, lb, ba, bb = battle(S, tgt, go, dfd, a, b, "war", org=A.id) if len(dfd) else (0, 0, False, True)
            popa = max(getattr(A, "pop_last", 1000), 100)
            popb = max(getattr(B, "pop_last", 1000), 100)
            A.exhaustion[b] = A.exhaustion.get(b, 0) + 0.03 + 30 * la / popa
            B.exhaustion[a] = B.exhaustion.get(a, 0) + 0.03 + 30 * lb / popb
            if bb and not ba:
                S.occupier[tgt] = a
                S.occupied_since[int(tgt)] = S.tick
                S.log.act("siege", tgt, n=len(go), org=A.id)
            elif ba:
                back = go[pp.alive[go]]
                pp.prov[back] = A.capital
                pp.x[back], pp.y[back] = divmod(int(w.prov_capital[A.capital]), w.H)


def cleanup(S):
    for b in S.bands:
        if b.alive and b.goal == "loot":
            members = int((S.pp.alive & (S.pp.party == b.id)).sum())
            if members == 0:
                b.alive = False
                b.ended = S.year
    # an occupier that is no longer at war gives the province back
    for p in np.flatnonzero(S.occupier >= 0):
        o = S.occupier[p]
        own = S.prov_owner[p]
        if own < 0 or o not in S.states[own].wars:
            S.occupier[p] = -1
