"""Armed conflict: rebel bands, revolutions, coups, secessions, warlords and wars.

The common rule is "who holds the guns". A regime falls only when the armed people willing to
fight for a challenger outmatch the armed people still willing to fight for it, in the capital.
Soldiers obey or defect one by one, according to their pay, grievance, faith and patron.

Battles follow Lanchester's square law in spirit: each side's losses each season scale with the
other side's strength, so numbers compound. Mages add great power, and near strong mages guns
misfire (magic destabilizes technology), which is why massed rifles fear archmages."""

import numpy as np

from . import names, nobility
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
    nobility.settle(S)
    redress(S)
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
    # the crown's own men and the retainers of the houses that still answer its summons
    m = pp.alive & (S.side_of_org[pp.employer] == si) & np.isin(pp.occ, [OCC["soldier"], OCC["battlemage"]]) \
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


def battle(S, p, A, B, a_state, b_state, label, org=-1, kind="battle"):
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
    S.log.act(kind, p, n=len(A) + len(B), deaths=la + lb, org=org)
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
        if S.season == 0:
            nobility.muster(S, si, True)            # the king calls out his lords and tenants against the rebels
        field = loyal_soldiers(S, si, st.capital)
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
    if getattr(b, "noble", False):
        nobility.end_revolt(S, b, how)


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
        if b.goal == "redress":
            concede(S, b, si, forced=True)      # the commons hold the capital: the king yields to their face
            continue
        take_state(S, b, si)


def take_state(S, b, si):
    pp = S.pp
    st = S.states[si]
    lead = pp.one(b.leader)
    pret = pp.one(getattr(b, "pretender", -1))
    if pret >= 0:
        lead = pret                       # the lords fought for a claimant: he takes the crown, not they
    old_gov, old_ruler = st.gov, st.leader
    st.past_houses = getattr(st, "past_houses", set()) | ({st.house} if st.house >= 0 else set())
    # the fallen ruler, or his heir, does not forget
    orow = pp.one(old_ruler)
    if orow >= 0 and GOVERNMENTS[old_gov]["succession"] == "hereditary":
        heirs_ = nobility.heirs(S, old_ruler)
        hp, _ = nobility.eligible(S, heirs_[:3])
        nobility.add_claim(S, hp[0] if hp else old_ruler, "crown", si, 0.7, "heir of the deposed line")
    if b.goal == "revolution":
        gov = IDEOLOGY_GOVERNMENT.get(b.ideology, "Council")
        if b.ideology == "traditionalist":
            old_form = getattr(st, "gov_start", "Monarchy")
            gov = old_form if old_form in ("Monarchy", "Council", "Theocracy") else "Monarchy"
        change_government(S, si, gov, f"{'restoration' if b.ideology == 'traditionalist' else 'revolution'} led by {b.name}",
                          leader_row=lead, ideology=b.ideology)
        if gov == "Commune":
            st.party = b.id
    elif b.goal == "mage_coup":
        change_government(S, si, "Mage-ruled", "the mages seize power", leader_row=lead)
    elif getattr(b, "noble", False) and st.gov != "Monarchy":
        change_government(S, si, "Monarchy", f"{b.name} takes the capital", leader_row=lead)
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
    if getattr(b, "noble", False):
        nobility.end_revolt(S, b, "took power")
    elif st.gov in ("Warlord", "Junta") and lead >= 0:
        # a conqueror pays his captains in land: the lords who stood against him lose theirs
        caps = fs[np.argsort(-(pp.skill[fs, SK["martial"]] + pp.rep[fs]))[:4]] if len(fs) else np.array([lead])
        nobility.enfeoff(S, si, [int(lead)] + [int(x) for x in caps if x != lead])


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
                        serfdom=False, schooling=GOVERNMENTS[gov]["schooling"] * S.P.get("schooling_scale", 1.0), cash=b.cash,
                        color=tuple(S.rng.uniform(0.2, 0.85, 3)),
                        lineage=f"broke away from {S.states[old].name}" if old >= 0 else "rose from the chaos")
        new.mage_policy = 2 if GOVERNMENTS[gov]["mage_policy"] == "expel" else 0
        if old >= 0:
            from . import tech
            tech.new_state(S, new, parent=S.states[old])
            new.law = S.states[old].law if S.states[old].law != "arcane" else "primogeniture"
        new.authority = 0.4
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
        if getattr(b, "noble", False):
            nobility.end_revolt(S, b, "took power")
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
        if S.year - S.last_rising[p] < 12:      # a province that has risen and been answered stays quiet a while
            continue
        here = np.flatnonzero(adult & (pp.prov == p))
        if len(here) < 20:
            continue
        g = pp.griev[here].mean()
        if S.unrest_prov[p] < 0.4 and not (S.control[p] < 0.25 and g > 1.5):
            continue
        cand = here[(pp.amb[here] > 0.3) & (pp.trust[here] < 0.15) & (pp.notable[here] | (pp.rep[here] > 0.5)
                                                                         | (pp.occ[here] == OCC["landlord"]))]
        cand = cand[~np.isin(pp.pid[cand], [st.leader] + st.council) & (pp.rank[cand] < 3)]
        if len(cand) == 0:
            continue
        clients = np.bincount(np.maximum(pp.idx(pp.patron[here]), 0), minlength=pp.n)
        score = pp.amb[cand] + 0.5 * pp.rep[cand] + 0.3 * pp.skill[cand, SK["martial"]] + 0.02 * clients[cand] - pp.trust[cand]
        lead = cand[np.argmax(score)]
        mot = motivation(S, here)
        support = (mot > 1.1).sum() * 0.4 + (clients[lead]) * 0.6
        oppo = len(loyal_soldiers(S, si, p)) + 0.3 * len(loyal_soldiers(S, si, st.capital)) * np.exp(-w.T[st.capital, p] / 40)
        caution = P["rebellion_caution"] * (1 + 0.3 * pp.E[lead] + 0.2 * pp.C[lead] - 0.3 * pp.amb[lead])
        if not pp.noble[lead]:
            caution *= 1.3                 # men without birth or retainers find fewer willing to follow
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
        elif not pp.noble[lead] and (nobility.has_lords(st) or st.gov == "Council"):
            # commoners do not rise to be king. They rise against a tax, a lord, a famine, and ask
            # the king (whose evil counsellors are to blame) to put it right
            goal = "redress"
            hungry = pp.nutr[here].mean() < 0.9
            recent_tax = S.year - getattr(st, "estates_year", -999) <= 3 or st.tax_rate > 0.13
            if st.serfdom and rng.random() < 0.6:
                claim = "an end to serfdom"
            elif recent_tax:
                claim = "relief from the new taxes"
            elif hungry:
                claim = "bread"
            else:
                claim = "their old rights"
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
        S.last_rising[p] = S.year
        if goal == "redress":
            b.name = f"the commons of {w.prov_names[p]}"
            S.log.note("rising", f"The commons of {w.prov_names[p]} rise {len(first)} strong under {lname}, "
                       f"demanding {claim}.", org=b.id, state=si)
        else:
            why = {"restoration": "to restore the old house", "faith": "for the faith", "home rule": "for home rule",
                   "lordship": "to make himself its lord"}.get(claim, f"claiming {claim}")
            S.log.note("rising", f"{lname} raises {len(first)} in {w.prov_names[p]} {why}.", org=b.id, state=si)
        busy.add(p)


def redress(S):
    """A rising of the commons ends one of three ways: it is cut down, it melts away, or the crown,
    hard pressed, promises what was asked. Promises made to rebels were cheap: when the commons had
    gone home Richard II took back every charter he had sealed at Mile End ("villeins ye are, and
    villeins ye shall remain")."""
    pp, rng = S.pp, S.rng
    for si, st in enumerate(S.states):
        pr = getattr(st, "promise", None)
        if not st.alive or pr is None or S.year <= pr["year"]:
            continue
        st.promise = None
        r = pp.one(st.leader)
        if r < 0 or st.leader != pr["ruler"]:
            continue                                  # a new ruler inherits the settlement
        strong = not st.wars and not any(b.alive and b.target == si and b.goal != "loot" for b in S.bands)
        if strong and rng.random() < 0.45 - 0.2 * float(pp.A[r]) + 0.15 * float(pp.amb[r]):
            st.tax_rate = max(st.tax_rate, pr["tax"])
            if pr["serfdom"]:
                st.serfdom = True
            lead = pp.one(pr["leader"])
            if lead >= 0:
                kill(S, np.array([lead]), cause="execution")
            here = np.flatnonzero(pp.alive & (pp.prov == pr["prov"]))
            pp.griev[here] += 0.4
            pp.fear[here] += 0.4
            st.legitimacy -= 0.05
            S.log.change(si, "policy", policy="promises revoked", prov=pr["prov"])
            S.log.note("reform", f"With the commons gone home, {st.ruler_title} {S.name(st.leader)} of {st.name} takes "
                       f"back what was promised at {S.world.prov_names[pr['prov']]}"
                       + (f" and hangs {S.name(pr['leader'])}." if lead >= 0 else "."), state=si)
    for b in S.bands:
        if not b.alive or b.goal != "redress" or S.tick - b.started_tick < 2:
            continue
        si = b.target
        st = S.states[si]
        if not st.alive:
            dissolve(S, b, "irrelevant")
            continue
        fs = fighters(S, b.id)
        es, _ = strength(S, loyal_soldiers(S, si), si)
        eb, _ = strength(S, fs, None)
        r = pp.one(st.leader)
        stubborn = (float(pp.amb[r]) - float(pp.A[r])) if r >= 0 else 0.0
        pressed = eb > 0.7 * es or (bool(st.wars) and eb > 0.3 * es) or len(b.held) >= 2 or st.regent >= 0
        if pressed and rng.random() < 0.3 - 0.1 * stubborn:
            concede(S, b, si)


def concede(S, b, si, forced=False):
    pp = S.pp
    st = S.states[si]
    old_tax, was_serf = st.tax_rate, False
    what = b.claim
    if what == "an end to serfdom" and st.serfdom:
        st.serfdom = False
        was_serf = True
        gave = "declares the serfs free"
    elif what == "bread":
        give = 0.25 * max(st.cash, 0.0)
        here = np.flatnonzero(pp.alive & np.isin(pp.prov, list(set(b.held) | {b.prov})) & (S.age >= 16))
        if len(here) and give > 0:
            st.cash -= give
            pp.wealth[here] += give / len(here)
        gave = "opens its granaries and purse"
    else:
        st.tax_rate = max(0.04, st.tax_rate - 0.02)
        gave = "lifts the tax" if "tax" in what else "confirms the old customs"
    here = np.flatnonzero(pp.alive & np.isin(pp.prov, list(set(b.held) | {b.prov})))
    pp.griev[here] *= 0.6
    st.promise = dict(year=S.year, ruler=st.leader, leader=b.leader, prov=int(b.prov), tax=old_tax, serfdom=was_serf)
    b.outcome = "concession"
    S.log.change(si, "concession", band=b.id, policy=gave, forced=bool(forced))
    S.log.note("charter", f"{st.ruler_title} {S.name(st.leader)} of {st.name} {gave} "
               f"{'at the demand of' if forced else 'to be rid of'} {b.name}; they go home.", state=si, org=b.id)
    S.refresh_state_arrays()
    dissolve(S, b, "concession")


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
            elif st.gov == "Monarchy":
                # in a kingdom the man with the army does not abolish the crown: he puts it on
                # (Henry Bolingbroke in 1399, Richard of Gloucester in 1483). The line he set aside
                # keeps its claim, and its friends
                old = st.leader
                heirs_ = nobility.heirs(S, old) if old >= 0 else []
                hp, _ = nobility.eligible(S, heirs_[:3])
                loser = hp[0] if hp else old
                st.past_houses = getattr(st, "past_houses", set()) | ({st.house} if st.house >= 0 else set())
                choose_ruler(S, si, "usurped the throne", forced=g)
                if loser >= 0 and loser != st.leader:
                    nobility.add_claim(S, loser, "crown", si, 0.75, "heir of the line the usurper set aside")
                st.legitimacy = min(st.legitimacy, 0.0)
                for h in S.houses:
                    if h.alive and h.realm == si and h.rank >= 3 and h.hid != st.house:
                        h.grudge += 0.1
                S.log.note("succession", f"{S.name(gpid)} seizes the crown of {st.name} with the army at his back.",
                           state=si, pid=gpid, house=int(pp.house[g]))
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
        st.authority = 0.3
        nobility.enfeoff(S, si, [int(lead)], provs=[int(p)])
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
    """What a realm can bring to a war: its paid soldiers and mages, its own tenants, and the
    retinues and levies of the lords who will answer the summons."""
    e, m = strength(S, loyal_soldiers(S, si), si)
    st = S.states[si]
    pop = getattr(S, "pop_prov", None)
    call = 0.0
    if pop is not None:
        own = S.prov_owner == si
        if nobility.has_lords(st):
            call = nobility.crown_might(S, si) - 0.0
            call = max(0.0, call - e) + sum(nobility.LEVY_Q * (h.lands + 0.5 * getattr(h, "shire", 0.0)) * h.loyalty
                                            for h in S.houses if h.alive and h.realm == si and h.revolt < 0
                                            and h.loyalty > 0.3)
        else:
            call = nobility.LEVY_Q * 0.6 * float(pop[own].sum())
    return e + 8 * m + call


def neighbours(S):
    """Which realms share a border."""
    w = S.world
    own = S.prov_owner
    out = {}
    for p in range(w.n_prov):
        o = int(own[p])
        if o < 0:
            continue
        for q in w.prov_adj[p]:
            e = int(own[q])
            if e >= 0 and e != o:
                out.setdefault(o, set()).add(e)
    return out


def house_tie(S, a, b, years=25):
    """Whether the ruling houses of two realms are bound by a recent marriage."""
    ha = S.house_by_hid.get(S.states[a].house)
    hb = S.states[b].house
    return ha is not None and hb >= 0 and S.year - ha.allies.get(hb, -999) < years


def wars(S):
    """Why rulers go to war. Mostly for claims: their own, their kin's or their vassals', to a
    province or a crown that the law of inheritance or an old conquest says should be theirs.
    Sometimes for the faith. Rarely for nothing but appetite, and that costs them at home."""
    pp, rng, w, P = S.pp, S.rng, S.world, S.P
    alive = [i for i, s in enumerate(S.states) if s.alive]
    strength_of = {i: state_strength(S, i) for i in alive}
    for si in alive:
        st = S.states[si]
        for e in list(st.wars):
            ex = st.exhaustion.get(e, 0)
            goal = st.war_goal.get(e)
            won = goal is not None and goal.get("provs") and all(S.occupier[p] == si for p in goal["provs"])
            if ex > 1.0 or not S.states[e].alive or rng.random() < (0.35 if won else 0.05):
                make_peace(S, si, e)
    neigh = neighbours(S)
    # which crown would fight for each claim: the claimant's own, or the one his house serves
    press = {}
    for c in S.claims:
        if c["strength"] < 0.25:
            continue
        r = pp.one(c["pid"])
        if r < 0:
            continue
        ruler_of = next((i for i in alive if S.states[i].leader == c["pid"]), -1)
        h = nobility.house_of_row(S, r)
        home = ruler_of if ruler_of >= 0 else (h.realm if h is not None and h.alive else int(S.prov_owner[pp.prov[r]]))
        tgt = c["target"] if c["kind"] == "crown" else int(S.prov_owner[c["target"]])
        if home < 0 or tgt < 0 or home == tgt or home not in strength_of or tgt not in strength_of:
            continue
        royal = ruler_of >= 0 or (h is not None and h.hid == S.states[home].house)
        press.setdefault(home, []).append((c, tgt, royal))
    for si in alive:
        st = S.states[si]
        if not st.alive or st.wars or st.regent >= 0 or st.cash < 0.3 * getattr(st, "revenue_last", 1):
            continue
        truce = getattr(st, "truce", {})
        r = pp.one(st.leader)
        if r < 0:
            continue
        amb, agree, piety, openness = float(pp.amb[r]), float(pp.A[r]), float(pp.piety[r]), float(pp.O[r])
        near = neigh.get(si, set())
        options = []
        for c, e, royal in press.get(si, []):
            if e not in near or not S.states[e].alive or truce.get(e, -999) > S.year:
                continue
            E = S.states[e]
            weak = 0.2 * (E.regent >= 0) + 0.12 * (E.legitimacy < 0) \
                + 0.15 * any(b.alive and b.target == e and b.goal != "loot" and b.peak >= 10 for b in S.bands)
            motive = 0.15 + 0.7 * c["strength"] + 0.25 * amb + 0.2 * royal + weak - 0.25 * agree \
                - 0.35 * house_tie(S, si, e)
            cb = dict(kind=c["kind"], provs=[c["target"]] if c["kind"] == "county" else [], claimant=c["pid"],
                      basis=c["basis"], royal=bool(royal))
            options.append((motive, e, cb, 1.2))
        mine = np.flatnonzero(S.prov_owner == si)
        for e in near:
            E = S.states[e]
            if not E.alive or truce.get(e, -999) > S.year:
                continue
            if E.religion != st.religion and piety > 0.75 and openness < -0.3:
                options.append((0.3 + 0.5 * piety - 0.3 * agree, e, dict(kind="holy", provs=[]), 1.4))
            border = [q for p in mine for q in w.prov_adj[p] if S.prov_owner[q] == e]
            rich = sum(w.dep_init[d] / 300 for d in np.flatnonzero(np.isin(w.dep_prov, border) & w.dep_known))
            lawless = 0.3 * (st.gov in ("Warlord", "Junta"))
            motive = 0.4 * amb + 0.25 * min(rich, 2) + lawless - 0.3 * agree - 0.15 - 0.35 * house_tie(S, si, e)
            if st.gov in ("Monarchy", "Theocracy", "Mage-ruled") and motive > 0.55 and border:
                # a king who wants a province sets his lawyers to find him a right to it first
                # (Louis XIV's chambers of reunion; Frederick's claim to Silesia)
                if rng.random() < 0.25 and not any(c["pid"] == st.leader and c["kind"] == "county"
                                                   and S.prov_owner[c["target"]] == e for c in S.claims):
                    nobility.add_claim(S, st.leader, "county", int(rng.choice(border)), 0.4,
                                       "a right his lawyers found in the archives")
                motive -= 0.3
            options.append((motive, e, dict(kind="conquest", provs=[]), 1.7))
        if not options:
            continue
        motive, e, cb, need = max(options, key=lambda o: o[0])
        odds = strength_of[si] / max(strength_of.get(e, 1), 1)
        if motive > 0.75 and odds > need and rng.random() < 0.3 * P["claim_wars"]:
            declare_war(S, si, e, cb)
            # the defender's kin by marriage may come to his aid, if they can reach the attacker
            for c3 in list(neigh.get(si, set())):
                T3 = S.states[c3]
                if c3 in (si, e) or not T3.alive or T3.wars or T3.regent >= 0:
                    continue
                if house_tie(S, c3, e) and not house_tie(S, c3, si) and rng.random() < 0.5:
                    declare_war(S, c3, si, dict(kind="ally", provs=[], of=e))


def cb_text(S, a, b, cb):
    """One line on what a war is about, for the chronicle."""
    A, B = S.states[a], S.states[b]
    k = cb.get("kind", "conquest")
    if k == "county":
        place = S.world.prov_names[cb["provs"][0]]
        who = S.name(cb["claimant"])
        return (f"{A.name} goes to war with {B.name} for {who}'s claim to {place} ({cb.get('basis', 'an old claim')}).")
    if k == "crown":
        return (f"{A.name} goes to war with {B.name} to put {S.name(cb['claimant'])} on its throne "
                f"({cb.get('basis', 'a claim by blood')}).")
    if k == "holy":
        return f"{A.name} declares a war of faith on {B.name}."
    if k == "ally":
        return f"{A.name} takes the field against {B.name} in aid of its kin in {S.states[cb['of']].name}."
    return f"{A.name} falls upon {B.name} without pretext."


def declare_war(S, a, b, cb=None):
    cb = cb or dict(kind="conquest", provs=[])
    A, B = S.states[a], S.states[b]
    A.wars.add(b)
    B.wars.add(a)
    A.exhaustion[b] = 0.0
    B.exhaustion[a] = 0.0
    A.war_start = B.war_start = S.year
    A.war_goal[b] = cb
    B.war_goal.pop(a, None)
    S.log.change(a, "war", enemy=b, cb=cb.get("kind"), provs=list(cb.get("provs", [])),
                 claimant=int(cb.get("claimant", -1)), basis=cb.get("basis", ""), of=int(cb.get("of", -1)))
    S.log.note("war", cb_text(S, a, b, cb), state=a, enemy=b, cb=cb.get("kind"))
    S.wars_declared += 1
    if cb.get("kind") == "conquest":
        # war without a cause offends the lords who must pay for it
        for h in S.houses:
            if h.alive and h.realm == a and h.rank >= 3:
                h.grudge += 0.05
    for si in (a, b):
        nobility.muster(S, si, True)
    # lords who hold land under both crowns must choose: their counties go over to their own king
    for x, y in ((a, b), (b, a)):
        for p in np.flatnonzero((S.prov_owner == y) & (S.title_house >= 0)):
            h = S.house_by_hid.get(int(S.title_house[p]))
            if h is not None and h.alive and h.realm == x and S.occupier[p] < 0 and p != S.states[y].capital:
                S.occupier[p] = x
                S.occupied_since[int(p)] = S.tick - S.TPY
    S.refresh_state_arrays()


def make_peace(S, a, b):
    """Peace gives the victor what the war was about, if he holds it: the claimed province, or the
    crown. A war without a claim keeps what it has taken."""
    pp = S.pp
    A, B = S.states[a], S.states[b]
    A.wars.discard(b)
    B.wars.discard(a)
    # a truce holds for some years: treasuries are empty, and oaths were sworn
    for X, y in ((A, b), (B, a)):
        if not hasattr(X, "truce"):
            X.truce = {}
        X.truce[y] = S.year + int(S.rng.integers(6, 15))
    goal_a, goal_b = A.war_goal.pop(b, None), B.war_goal.pop(a, None)
    goal = goal_a or goal_b or dict(kind="conquest", provs=[])
    aggr, dfd = (a, b) if (goal_a or not goal_b) else (b, a)
    held = {a: [], b: []}
    for p in np.flatnonzero(S.occupier >= 0):
        occ, own = int(S.occupier[p]), int(S.prov_owner[p])
        if {occ, own} == {a, b}:
            if S.tick - S.occupied_since.get(int(p), S.tick) >= S.TPY:
                held[occ].append(int(p))
            S.occupier[p] = -1
    gained = {a: [], b: []}
    kind = goal.get("kind", "conquest")
    D = S.states[dfd]
    n_d = int((S.prov_owner == dfd).sum())
    crown_won = False
    if kind == "county":
        gained[aggr] = [p for p in goal["provs"] if p in held[aggr]]
    elif kind == "crown":
        crown_won = D.alive and (D.capital in held[aggr] or len(held[aggr]) >= 0.5 * n_d)
    elif kind == "conquest" or kind == "holy":
        gained[aggr] = held[aggr][:3]
    if not gained[aggr] and not crown_won and len(held[dfd]) >= 2:
        gained[dfd] = held[dfd][:1]           # the attacker beaten back pays with a border province
    claimant_row = pp.one(goal.get("claimant", -1))
    if kind in ("county", "crown") and not gained[aggr] and not crown_won:
        for c in S.claims:                    # a claim that failed in the field is worth less at the next parley
            if c["pid"] == goal.get("claimant") and c["kind"] == kind:
                c["strength"] *= 0.6
    for winner, provs in gained.items():
        if not provs:
            continue
        loser = b if winner == a else a
        L = S.states[loser]
        for p in provs:
            old_count = int(S.title_holder[p])
            S.prov_owner[p] = winner
            if L.alive and L.leader >= 0:
                nobility.add_claim(S, L.leader, "county", p, 0.55, "lost in war")
            if winner == aggr and kind == "county" and claimant_row >= 0:
                if old_count >= 0 and old_count != goal["claimant"]:
                    nobility.add_claim(S, old_count, "county", p, 0.5, "dispossessed by conquest")
                nobility.give_county(S, p, claimant_row, "conquest", quiet=True)
        L.lost_to = getattr(L, "lost_to", {}) | {winner: S.year}
        S.log.change(winner, "border", gained=provs, from_state=loser)
    S.log.change(a, "peace", enemy=b, gained_a=gained[a], gained_b=gained[b], cb=kind, crown=bool(crown_won))
    txt = ", ".join(f"{S.states[k].name} takes {', '.join(S.world.prov_names[p] for p in v)}"
                    for k, v in gained.items() if v) or "no lands change hands"
    if crown_won:
        who = goal["claimant"]
        if S.states[aggr].leader == who:
            S.log.note("peace", f"Peace between {A.name} and {B.name}: {S.name(who)} takes the crown of {D.name}.",
                       state=a, enemy=b)
            nobility.merge_realms(S, aggr, dfd, "conquest")
        elif claimant_row >= 0:
            S.log.note("peace", f"Peace between {A.name} and {B.name}: {S.name(who)} is set on the throne of "
                       f"{D.name}.", state=a, enemy=b)
            if D.gov not in ("Monarchy",):
                change_government(S, dfd, "Monarchy", f"placed on the throne by {S.states[aggr].name}",
                                  leader_row=claimant_row)
            else:
                choose_ruler(S, dfd, f"placed on the throne by {S.states[aggr].name}", forced=claimant_row)
            ha, hd = S.house_by_hid.get(S.states[aggr].house), S.house_by_hid.get(D.house)
            if ha is not None and hd is not None and ha.hid != hd.hid:
                ha.allies[hd.hid] = S.year
                hd.allies[ha.hid] = S.year
    else:
        S.log.note("peace", f"Peace between {A.name} and {B.name}: {txt}.", state=a, enemy=b)
    # those who only came to help go home with the peace
    for x, y in ((a, b), (b, a)):
        X = S.states[x]
        for c3 in list(X.wars):
            g3 = S.states[c3].war_goal.get(x)
            if g3 is not None and g3.get("kind") == "ally" and g3.get("of") == y:
                make_peace(S, x, c3)
    for si in (a, b):
        st = S.states[si]
        if st.alive and not st.wars:
            nobility.muster(S, si, False)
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
            if S.season == 0:
                nobility.muster(S, a, True)          # each spring the host gathers again
            field = loyal_soldiers(S, a, A.capital)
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
    # lords go home when there is no one left to fight
    for si, st in enumerate(S.states):
        if st.alive and not st.wars and not ((S.prov_owner == si) & (S.held_by >= 0)).any():
            if getattr(st, "levied", False) or any(getattr(h, "mustered", False) or getattr(h, "levied", False)
                                                   for h in S.houses if h.alive and h.realm == si and h.revolt < 0):
                nobility.muster(S, si, False)
