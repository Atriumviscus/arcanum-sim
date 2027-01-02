"""Crown and nobility: houses, estates, titles, inheritance, marriage, claims.

Land is held in manors. A manor belongs to a noble house, to the church, to the crown, or to the
village itself (free land pays no rent). The lord of the greatest manor of a province holds it as
its count; a count with several counties is styled duke; over them is the crown. Lords keep armed
retainers out of their rents, and those retainers follow the lord, not the king.

Nothing here decides who wins. Titles pass by each realm's law of inheritance, through a register
of kin that remembers the dead (so a grandson can stand in his dead father's place). Whoever the
law passes over keeps a claim. Houses marry for advantage, and a marriage today is a claim for a
grandchild. A ruler who dies without a clear heir leaves several people with a case and the men to
argue it. A king who taxes without consent, curbs his magnates or is a child invites them to try.
Most wars before 1800 were of this kind: the Hundred Years' War, the Wars of the Roses, and the
wars of the Spanish, Polish and Austrian successions were all quarrels over who inherits what.

What tames the nobility is money. Rents stay where the land is, but taxes on trade and towns grow
with the economy; a crown that can pay more soldiers than its magnates can raise its authority,
and each step of authority takes a little more from them."""

import numpy as np

from . import names
from .config import GOVERNMENTS, OCC, SK
from .orgs import Band, House

NOBLE, CHURCH, CROWN, FREE = 0, 1, 2, 3          # who holds a manor
LORD_GOVS = ("Monarchy", "Theocracy", "Mage-ruled", "Junta", "Warlord")
RANKS = {"Monarchy": ["", "", "Baron", "Count", "Duke", "King"],
         "Theocracy": ["", "", "Baron", "Count", "Duke", "Hierarch"],
         "Mage-ruled": ["", "", "Adept", "Magister", "Archon", "Archmage"],
         "Junta": ["", "", "Baron", "Count", "Duke", "General"],
         "Warlord": ["", "", "Captain", "Lord", "Warden", "Warlord"],
         "Council": ["", "", "", "", "", "First Councillor"],
         "Commune": ["", "", "", "", "", "Chairman"]}
RANKS_F = {"Baron": "Baroness", "Count": "Countess", "Duke": "Duchess", "King": "Queen", "Lord": "Lady"}
MAGE_OCC = (OCC["mage"], OCC["apprentice"])


def has_lords(st):
    """Whether lords hold titles and keep retinues under this government."""
    return st is not None and st.alive and st.gov in LORD_GOVS


def birth_year(S, row):
    return int(S.P["start_year"] + np.floor(int(S.pp.birth[row]) / S.TPY))


# ====================================================================== the register of kin
def register(S, row, given=None):
    """Enter someone in the register of noble kin (kept after death, so lines of descent can be
    followed through the dead)."""
    pp = S.pp
    pid = int(pp.pid[row])
    rec = S.peer.get(pid)
    if rec is not None:
        return rec
    fa, mo = int(pp.father[row]), int(pp.mother[row])
    female = bool(pp.female[row])
    rec = dict(h=int(pp.house[row]), f=female, b=birth_year(S, row), bt=int(pp.birth[row]), d=-1, fa=fa, mo=mo,
               sp=[], t=[], ch=[], c="", g=given or names.given_name(S.P["seed"], pid, female))
    S.peer[pid] = rec
    S.peer_alive.add(pid)
    for par in (fa, mo):
        pr = S.peer.get(par)
        if pr is not None and pid not in pr["ch"]:
            pr["ch"].append(pid)
    kids = np.flatnonzero((pp.father == pid) | (pp.mother == pid))
    for k in kids:
        kp = int(pp.pid[k])
        if kp in S.peer and kp not in rec["ch"]:
            rec["ch"].append(kp)
    sp = int(pp.spouse[row])
    if sp >= 0:
        rec["sp"].append(sp)
        sr = S.peer.get(sp)
        if sr is not None and pid not in sr["sp"]:
            sr["sp"].append(pid)
    return rec


def given_name(S, pid, female=False):
    rec = S.peer.get(pid)
    if rec is not None:
        return rec["g"]
    return names.given_name(S.P["seed"], pid, female)


def house_label(S, hid):
    return S.house_names.get(hid) or names.house_name(S.P["seed"], hid)


def _unique_house_name(S, hid):
    taken = set(S.house_names.values())
    k = 0
    while True:
        nm = names.house_name(S.P["seed"], hid, k)
        if nm not in taken:
            return nm
        k += 1


def found_house(S, row, realm, seat, origin, mage=False, new_id=False):
    """Raise a family to the nobility. With new_id the founder and his descendants take a new
    house number (a commoner's surname is shared by too many cousins to ennoble them all)."""
    pp = S.pp
    pid = int(pp.pid[row])
    hid = int(pp.house[row])
    if new_id or (hid in S.house_by_hid):
        hid = S.next_house
        S.next_house += 1
        fam = [row]
        frontier = [pid]
        for _ in range(4):                      # his children, grandchildren... in the male line
            if not frontier:
                break
            kids = np.flatnonzero(pp.alive & np.isin(pp.father, frontier))
            fam.extend(kids.tolist())
            frontier = pp.pid[kids[~pp.female[kids]]].tolist()
        pp.house[np.array(fam)] = hid
        for r in fam:
            rec = S.peer.get(int(pp.pid[r]))
            if rec is not None:
                rec["h"] = hid
    S.house_names[hid] = _unique_house_name(S, hid)
    h = S.add_org(House, kind="house", name="House " + S.house_names[hid], hid=hid, seat=int(seat), realm=int(realm),
                  origin=origin, mage=mage, leader=pid, loyalty=float(np.clip(S.rng.normal(0.6, 0.12), 0.2, 0.95)))
    h.arms = names.arms(S.P["seed"], hid)
    h.motto = names.motto(S.P["seed"], hid)
    h.targets = {"soldier": 0}
    h.landless_since = -1
    h.counties_ever = 0
    h.mustered = False
    S.house_by_hid[hid] = h
    members = np.flatnonzero(pp.alive & (pp.house == hid))
    pp.noble[members] = True
    for r in members:
        register(S, r)
    sp = pp.idx(pp.spouse[members])
    sp = sp[sp >= 0]
    pp.noble[sp] = True
    for r in sp:
        register(S, r)
    S.remember(pid)
    return h


def house_of_row(S, row):
    return S.house_by_hid.get(int(S.pp.house[row]))


def ensure_house(S, row, realm, seat, origin):
    h = house_of_row(S, row)
    if h is not None and h.alive:
        return h
    return found_house(S, row, realm, seat, origin, new_id=True)


# ====================================================================== setup
def setup(S):
    """Divide the land into manors, seat lords on them, name the counts, and open the register."""
    P, rng, w, pp = S.P, S.rng, S.world, S.pp
    n = w.n_prov
    S.peer, S.peer_alive = {}, set()
    S.claims = []
    S.house_by_hid, S.house_names = {}, {}
    S.death_cause = {}
    S.marriages = []                      # (year, husband pid, wife pid) for the great houses
    S.title_holder = np.full(n, -1, np.int64)
    S.title_house = np.full(n, -1, np.int64)
    pop = np.bincount(pp.prov[pp.alive], minlength=n)
    age = S.age
    prov_l, share_l, kind_l, church_l = [], [], [], []
    for p in range(n):
        si = int(S.prov_owner[p])
        st = S.states[si] if si >= 0 else None
        mix = P["land_mix"][st.gov if st else "Monarchy"]
        if mix["free"] >= 1:
            continue
        free = float(np.clip(mix["free"] + rng.normal(0, 0.06), 0.0, 0.8))
        k = int(np.clip(round(pop[p] / P["manor_size"]), 1, 5))
        sh = rng.dirichlet(np.full(k, 3.0)) * (1 - free)
        capital = st is not None and st.capital == p
        rel = st.religion if st else int(np.bincount(pp.religion[pp.prov == p], minlength=len(S.religion_names)).argmax())
        c1 = mix["church"] / (1 - mix["free"])
        c2 = c1 + mix["crown"] / (1 - mix["free"])
        for j in range(k):
            u = rng.random()
            kind = CHURCH if u < c1 else CROWN if (capital or u < c2) else NOBLE
            prov_l.append(p)
            share_l.append(sh[j])
            kind_l.append(kind)
            church_l.append(rel)
    S.manor_prov = np.array(prov_l, np.int64)
    S.manor_share = np.array(share_l)
    S.manor_kind = np.array(kind_l, np.int8)
    S.manor_church = np.array(church_l, np.int64)
    S.manor_holder = np.full(len(prov_l), -1, np.int64)
    nm = len(prov_l)

    for si, st in enumerate(S.states):
        g = st.gov
        st.authority = float(np.clip(P["crown_authority"] + rng.normal(0, 0.1), 0.15, 0.85)) if g != "Council" else 0.8
        laws = P["succession_laws"]
        st.law = {"Monarchy": str(rng.choice(list(laws), p=np.array(list(laws.values())) / sum(laws.values()))),
                  "Mage-ruled": "arcane", "Theocracy": "primogeniture"}.get(g, "primogeniture")
        mine = np.flatnonzero((S.manor_kind == NOBLE) & (S.prov_owner[S.manor_prov] == si))
        if len(mine) == 0:
            continue
        realm_p = S.prov_owner[pp.prov] == si
        if g == "Mage-ruled":
            cand = np.flatnonzero(realm_p & (pp.occ == OCC["mage"]))
            cand = cand[np.argsort(-(pp.attune[cand] + 0.05 * pp.study[cand]))]
            origin = "a lineage of mages"
        else:
            cand = np.flatnonzero(realm_p & (pp.occ == OCC["landlord"]) & (age >= 18))
            cand = cand[np.argsort(-pp.wealth[cand])]
            origin = "a patrician family" if g == "Council" else "old nobility"
        used = set()
        by_prov = {}
        for r in cand:
            by_prov.setdefault(int(pp.prov[r]), []).append(int(r))
        spare = [int(r) for r in cand]
        provs = np.unique(S.manor_prov[mine])
        for p in provs:
            ms = mine[S.manor_prov[mine] == p]
            ms = ms[np.argsort(-S.manor_share[ms])]
            local = [r for r in by_prov.get(int(p), []) if r not in used][:len(ms)]
            if not local:
                pick = next((r for r in spare if r not in used and int(pp.prov[r]) not in provs), None)
                if pick is None:
                    pick = next((r for r in spare if r not in used), None)
                if pick is None:          # no one of rank is left: the richest man of the province rises
                    here = np.flatnonzero((pp.prov == p) & ~pp.female & (age >= 25) & (age < 60)
                                          & ~np.isin(pp.occ, [OCC["mage"], OCC["apprentice"], OCC["soldier"]]))
                    if len(here) == 0:
                        S.manor_kind[ms] = CROWN
                        continue
                    pick = int(here[np.argmax(pp.wealth[here])])
                    pp.wealth[pick] += 40.0
                cell = int(w.prov_capital[p])
                pp.prov[pick] = p
                pp.x[pick], pp.y[pick] = divmod(cell, w.H)
                fam = np.flatnonzero((pp.father == pp.pid[pick]) & (age < 16))
                spo = pp.one(int(pp.spouse[pick]))
                for r in list(fam) + ([spo] if spo >= 0 else []):
                    pp.prov[r], pp.x[r], pp.y[r] = p, pp.x[pick], pp.y[pick]
                local = [pick]
            for j, m in enumerate(ms):
                r = local[j % len(local)]
                used.add(r)
                S.manor_holder[m] = pp.pid[r]
        for r in used:
            if g != "Mage-ruled":
                pp.occ[r] = OCC["landlord"]
                pp.employer[r] = -1
            if int(pp.house[r]) not in S.house_by_hid:
                found_house(S, r, si, int(pp.prov[r]), origin, mage=(g == "Mage-ruled"))
        if g != "Mage-ruled":
            left = np.array([r for r in cand if r not in used], np.int64)
            pp.occ[left] = OCC["merchant"]
        # counts: the greatest lord of each province, unless the crown keeps it
        if not has_lords(st):
            continue
        for p in provs:
            if p == st.capital or rng.random() < P["royal_demesne"]:
                continue
            ms = mine[S.manor_prov[mine] == p]
            ms = ms[S.manor_holder[ms] >= 0]
            if len(ms) == 0:
                continue
            tot = {}
            for m in ms:
                tot[int(S.manor_holder[m])] = tot.get(int(S.manor_holder[m]), 0.0) + S.manor_share[m]
            pid = max(tot, key=tot.get)
            S.title_holder[p] = pid
            S.title_house[p] = int(pp.house[pp.one(pid)])
        # a few magnates hold more than one county
        held = [int(p) for p in provs if S.title_holder[p] >= 0]
        for _ in range(int(0.3 * len(held))):
            a = int(rng.choice(held))
            nb = [q for q in w.prov_adj[a] if S.prov_owner[q] == si and S.title_holder[q] >= 0
                  and S.title_holder[q] != S.title_holder[a]]
            if nb:
                q = int(rng.choice(nb))
                S.title_holder[q] = S.title_holder[a]
                S.title_house[q] = S.title_house[a]
    for h in list(S.houses):
        _seed_kin(S, h)
    refresh_rent_share(S)
    houses_update(S, first=True)
    seed_old_claims(S)


def seed_old_claims(S):
    """History did not begin in the first year. Kings start with grandmothers from the house next
    door, lords with counties their grandfathers lost, royal uncles with a better right than the
    boy on the throne: the quarrels the first generation inherits (Edward III's claim to France
    came through his mother; the Wars of the Roses were an argument about Edward III's sons)."""
    from .conflict import neighbours
    rng, pp, w = S.rng, S.pp, S.world
    neigh = neighbours(S)
    start = S.year
    royal = {}
    for si, st in enumerate(S.states):
        if st.alive and st.leader >= 0 and st.gov in ("Monarchy", "Theocracy", "Mage-ruled") and st.leader in S.peer:
            royal[si] = S.house_by_hid.get(int(st.house))
    for a, ha in royal.items():
        A = S.states[a]
        for b in sorted(neigh.get(a, ())):
            hb = royal.get(b)
            B = S.states[b]
            if hb is None or ha is None or hb.hid == ha.hid or B.gov != "Monarchy":
                continue
            if rng.random() < 0.45:
                when = int(rng.integers(8, 60))
                ha.allies[hb.hid] = start - when
                hb.allies[ha.hid] = start - when
                kin = "mother" if when < 35 else "grandmother"
                add_claim(S, A.leader, "crown", b, float(rng.uniform(0.3, 0.6)),
                          f"his {kin} was a daughter of {house_label(S, hb.hid)}"
                          if not pp.female[pp.one(A.leader)] else f"her {kin} was a daughter of {house_label(S, hb.hid)}")
    own = S.prov_owner
    for p in range(w.n_prov):
        a = int(own[p])
        if a < 0 or S.title_holder[p] < 0:
            continue
        here = int(S.title_house[p])
        # across the border: a lord (or his king) on the other side whose forebears held this county
        abroad = [q for q in w.prov_adj[p] if own[q] >= 0 and own[q] != a]
        if abroad and rng.random() < 0.22:
            q = int(rng.choice(abroad))
            b = int(own[q])
            pid = int(S.title_holder[q]) if S.title_holder[q] >= 0 else int(S.states[b].leader)
            if pid in S.peer and S.peer[pid]["h"] != here:
                add_claim(S, pid, "county", p, float(rng.uniform(0.35, 0.65)),
                          rng.choice(["held by his grandfather and lost in war", "his mother's inheritance, never given up",
                                      "pledged to his house for a debt never repaid"]))
        # at home: the neighbour who says the old partition cheated his line
        rivals = [q for q in w.prov_adj[p] if own[q] == a and S.title_holder[q] >= 0 and S.title_house[q] != here]
        if rivals and rng.random() < 0.18:
            pid = int(S.title_holder[int(rng.choice(rivals))])
            if pid in S.peer:
                add_claim(S, pid, "county", p, float(rng.uniform(0.3, 0.6)),
                          rng.choice(["an old partition between brothers", "a grant the last king revoked",
                                      "his grandmother's dower lands"]))
    # the senior line set aside: a grown kinsman of the ruling house with a claim of his own
    for si, h in royal.items():
        st = S.states[si]
        if h is None or st.gov != "Monarchy" or rng.random() > 0.35:
            continue
        kin = [r for r in np.flatnonzero(pp.alive & (pp.house == h.hid) & ~pp.female & (S.age >= 18))
               if int(pp.pid[r]) != st.leader and int(pp.pid[r]) in S.peer]
        if kin:
            r = int(rng.choice(kin))
            add_claim(S, int(pp.pid[r]), "crown", si, float(rng.uniform(0.35, 0.55)), "the elder line, set aside a generation ago")


def _seed_kin(S, h):
    """The starting population knows who the children are but not who the grown-up sons, brothers
    and nephews are. Give each house a family: a dead father, a brother or sister or two, and
    grown children, drawn from people of the right ages in the province."""
    pp, rng = S.pp, S.rng
    age = S.age
    lord = pp.one(h.leader)
    if lord < 0:
        return
    pid, hid, p = int(pp.pid[lord]), h.hid, int(pp.prov[lord])
    la = float(age[lord])
    free = pp.alive & ~pp.noble & (pp.prov == p) & (pp.father < 0) & (pp.rank == 0) \
        & ~np.isin(pp.occ, [OCC["mage"], OCC["apprentice"], OCC["healer"], OCC["battlemage"]]) \
        & (pp.attune < S.P["minor_z"])

    def adopt(rows, father):
        for r in rows:
            r = int(r)
            pp.father[r] = father
            pp.house[r] = hid
            pp.noble[r] = True
            pp.wealth[r] += 8.0
            pp.edu[r] = max(pp.edu[r], 6.0)
            pp.religion[r] = pp.religion[lord]
            register(S, r)
            sp = pp.one(int(pp.spouse[r]))
            if sp >= 0:
                pp.noble[sp] = True
                register(S, sp)
            if not pp.female[r]:               # his children carry the name on
                kids = np.flatnonzero(pp.alive & (pp.father == pp.pid[r]))
                pp.house[kids] = hid
                pp.noble[kids] = True
                for k in kids:
                    register(S, int(k))

    ghost = S.next_ghost
    S.next_ghost -= 1
    S.peer[ghost] = dict(h=hid, f=False, b=birth_year(S, lord) - 28, bt=int(pp.birth[lord]) - 28 * S.TPY,
                         d=int(S.year) - int(rng.integers(1, 15)), fa=-1, mo=-1, sp=[], t=[], ch=[pid], c="natural",
                         g=names.given_name(S.P["seed"], ("ghost", hid), False))
    S.peer[pid]["fa"] = ghost
    pp.father[lord] = ghost
    sib = np.flatnonzero(free & (age >= 16) & (np.abs(age - la) <= 12))
    k = min(len(sib), int(rng.integers(0, 3)))
    if k:
        adopt(rng.choice(sib, k, replace=False), ghost)
    if la >= 36:
        grown = np.flatnonzero(free & (age >= 16) & (age <= la - 19) & (pp.father < 0))
        k = min(len(grown), int(rng.integers(0, 4)))
        if k:
            adopt(rng.choice(grown, k, replace=False), pid)
    # four houses in five begin with a man to carry the name on (the rest are the heiresses and
    # last-of-their-line that the first generation's marriages and escheats will turn on)
    men = pp.alive & (pp.house == hid) & ~pp.female & (pp.pid != pid)
    if not men.any() and rng.random() < 0.8:
        free &= ~pp.female & (pp.father < 0)
        pool, father = (np.flatnonzero(free & (age >= 14) & (age <= la - 19)), pid) if la >= 36 else \
                       (np.flatnonzero(free & (age >= 16) & (np.abs(age - la) <= 12)), ghost)
        if len(pool):
            adopt([int(rng.choice(pool))], father)


def refresh_rent_share(S):
    """Share of each province's farmland that pays rent to someone."""
    n = S.world.n_prov
    S.rent_share = np.bincount(S.manor_prov, S.manor_share * (S.manor_kind != FREE), minlength=n)
    S.noble_share = np.bincount(S.manor_prov, S.manor_share * (S.manor_kind == NOBLE), minlength=n)
    S.crown_share = np.bincount(S.manor_prov, S.manor_share * (S.manor_kind == CROWN), minlength=n)


# ====================================================================== titles
def style(S, pid, short=False):
    """How someone is styled: 'Count Aldric Ashwood of Vormark', 'King Aldric III of Rhunvaren'."""
    pp = S.pp
    rec = S.peer.get(pid)
    nm = S.name(pid)
    for si, st in enumerate(S.states):
        if st.alive and st.leader == pid:
            return f"{st.ruler_title} {nm}" if short else f"{st.ruler_title} {nm} of {st.name}"
    provs = np.flatnonzero(S.title_holder == pid)
    if len(provs):
        si = int(S.prov_owner[provs[0]])
        gov = S.states[si].gov if si >= 0 else "Monarchy"
        t = RANKS.get(gov, RANKS["Monarchy"])[4 if len(provs) >= 3 else 3] or "Lord"
        if rec is not None and rec["f"]:
            t = RANKS_F.get(t, t)
        return f"{t} {nm}" if short else f"{t} {nm} of {S.world.prov_names[int(provs[0])]}"
    return nm


def _title_note(S, rec, kind, target, how):
    rec["t"].append([kind, int(target), int(S.year), -1, how])


def _close_title(S, pid, kind, target):
    rec = S.peer.get(int(pid))
    if rec is None:
        return
    for t in rec["t"]:
        if t[0] == kind and t[1] == int(target) and t[3] < 0:
            t[3] = int(S.year)


def give_county(S, p, row, how, quiet=False):
    """Make someone count of a province."""
    pp = S.pp
    p = int(p)
    old = int(S.title_holder[p])
    old_h = int(S.title_house[p])
    si = int(S.prov_owner[p])
    if old >= 0:
        _close_title(S, old, "county", p)
    if row is None or row < 0:
        S.title_holder[p], S.title_house[p] = -1, -1
        S.log.change(si, "title", prov=p, old_house=old_h, new_house=-1, holder=-1, how=how)
        return None
    h = ensure_house(S, row, si, p, "raised to a county" if how == "grant" else "rose by " + how)
    pid = int(pp.pid[row])
    S.title_holder[p], S.title_house[p] = pid, h.hid
    pp.noble[row] = True
    _title_note(S, register(S, row), "county", p, how)
    S.log.change(si, "title", prov=p, old_house=old_h, new_house=h.hid, holder=pid, how=how)
    if old_h != h.hid and not quiet:
        S.log.note("title", f"{S.world.prov_names[p]} passes to {h.name} ({how}).", prov=p, house=h.hid, state=si)
    return h


def give_manor(S, m, row, how):
    pp = S.pp
    m = int(m)
    p = int(S.manor_prov[m])
    if row is None or row < 0:
        S.manor_holder[m] = -1
        return None
    h = ensure_house(S, row, int(S.prov_owner[p]), p, "came into land" if how != "grant" else "granted land")
    S.manor_kind[m] = NOBLE
    S.manor_holder[m] = int(pp.pid[row])
    pp.noble[row] = True
    register(S, row)
    return h


def add_claim(S, pid, kind, target, strength, basis):
    """Someone the law passed over, or who was dispossessed, keeps a claim."""
    pid, target = int(pid), int(target)
    rec = S.peer.get(pid)
    if rec is None or rec["d"] >= 0:
        return
    for c in S.claims:
        if c["pid"] == pid and c["kind"] == kind and c["target"] == target:
            c["strength"] = max(c["strength"], float(strength))
            return
    S.claims.append(dict(pid=pid, kind=kind, target=target, strength=float(strength), basis=basis, year=int(S.year)))


# ====================================================================== lines of descent
def _line(S, pid, agnatic, seen):
    """Living descendants in order of male-preference primogeniture; a dead child is represented
    by his or her own line, which comes before younger siblings."""
    rec = S.peer.get(pid)
    out = []
    if rec is None:
        return out
    kids = sorted((c for c in rec["ch"] if c in S.peer), key=lambda c: S.peer[c]["bt"])
    sons = [c for c in kids if not S.peer[c]["f"]]
    daus = [] if agnatic else [c for c in kids if S.peer[c]["f"]]
    for c in sons + daus:
        if c in seen:
            continue
        seen.add(c)
        if S.peer[c]["d"] < 0:
            out.append(c)
        out.extend(_line(S, c, agnatic, seen))
    return out


def heirs(S, pid, law="primogeniture"):
    """Everyone with a place in the succession to pid, nearest first: descendants, then brothers
    and sisters and their lines, then uncles and cousins."""
    agn = law == "agnatic"
    seen = {pid}
    order = _line(S, pid, agn, seen)
    cur = pid
    for _ in range(3):
        rec = S.peer.get(cur)
        if rec is None:
            break
        up = rec["fa"]
        if up is None or up == -1 or up not in S.peer:
            break
        order += _line(S, up, agn, seen)
        if up not in seen:
            seen.add(up)
        cur = up
    return order


def eligible(S, order, mage=False):
    """Rows of the living among a list of heirs. Outside mage lineages the attuned are passed
    over (they belong to the academies); within them only the attuned may inherit."""
    pp = S.pp
    if not order:
        return [], []
    rows = pp.idx(np.array(order, np.int64))
    out_p, out_r = [], []
    mz = S.P["mage_z"]
    for pid, r in zip(order, rows):
        if r < 0:
            continue
        if mage != bool(pp.attune[r] >= mz):
            continue
        out_p.append(int(pid))
        out_r.append(int(r))
    return out_p, out_r


def close_kin(S, a, b):
    """Siblings, parent and child, uncle and niece, or first cousins."""
    ra, rb = S.peer.get(a), S.peer.get(b)
    if ra is None or rb is None:
        return False
    pa = {x for x in (ra["fa"], ra["mo"]) if x is not None and x != -1}
    pb = {x for x in (rb["fa"], rb["mo"]) if x is not None and x != -1}
    if a in pb or b in pa or pa & pb:
        return True
    ga, gb = set(pa), set(pb)
    for x in pa:
        r = S.peer.get(x)
        if r:
            ga |= {y for y in (r["fa"], r["mo"]) if y is not None and y != -1}
    for x in pb:
        r = S.peer.get(x)
        if r:
            gb |= {y for y in (r["fa"], r["mo"]) if y is not None and y != -1}
    return bool(ga & gb)


# ====================================================================== the year
def yearly(S):
    births_and_deaths(S)
    inherit_titles(S)
    houses_update(S)
    court(S)
    sync_loyalty(S)
    grants(S)
    claims_update(S)
    private_wars(S)
    revolts(S)


def note_death(S, idx, cause):
    """Called when people are killed: remember how the noble ones died."""
    pp = S.pp
    nob = idx[pp.noble[idx] | pp.notable[idx]]
    for r in nob:
        S.death_cause[int(pp.pid[r])] = cause


def births_and_deaths(S):
    pp, rng = S.pp, S.rng
    # children born into noble houses this year
    new = np.flatnonzero(pp.alive & (S.age < 1.0) & ~pp.noble)
    if len(new):
        fa = S.kin_father[new]
        ok = (fa >= 0) & pp.noble[np.maximum(fa, 0)]
        for r, f in zip(new[ok], fa[ok]):
            if int(pp.house[f]) not in S.house_by_hid:
                continue                        # the father married into the nobility; his name carries no title
            pp.noble[r] = True
            pp.rank[r] = 1
            g = None
            frec = S.peer.get(int(pp.pid[f]))
            u = rng.random()
            if frec is not None:                # dynastic names: after a grandfather, a father, a grandmother
                if not pp.female[r]:
                    gf = S.peer.get(frec["fa"])
                    g = gf["g"] if (gf is not None and u < 0.35) else frec["g"] if u < 0.5 else None
                else:
                    gm = S.peer.get(frec["mo"])
                    g = gm["g"] if (gm is not None and u < 0.3) else None
            register(S, r, given=g)
    # deaths among the registered
    if S.peer_alive:
        arr = np.fromiter(S.peer_alive, np.int64, len(S.peer_alive))
        rows = pp.idx(arr)
        for pid in arr[rows < 0]:
            pid = int(pid)
            rec = S.peer[pid]
            rec["d"] = int(S.year)
            rec["c"] = S.death_cause.pop(pid, "natural")
            for t in rec["t"]:
                if t[3] < 0:
                    t[3] = int(S.year)
            S.peer_alive.discard(pid)
    S.death_cause.clear()


def _law_for(S, p, house):
    si = int(S.prov_owner[p])
    st = S.states[si] if si >= 0 else None
    if house is not None and house.mage:
        return "arcane"
    if st is None or not st.alive:
        return "primogeniture"
    if st.gov == "Council":
        return "partible"
    if st.law in ("elective", "arcane"):
        return "primogeniture"
    return st.law


def inherit_titles(S):
    """The lands and titles of the dead pass by the law of the realm where they lie."""
    pp = S.pp
    hold = set(int(x) for x in S.title_holder[S.title_holder >= 0])
    hold |= set(int(x) for x in S.manor_holder[(S.manor_kind == NOBLE) & (S.manor_holder >= 0)])
    if not hold:
        return
    arr = np.array(sorted(hold), np.int64)
    rows = pp.idx(arr)
    for pid in arr[rows < 0]:
        pass_estate(S, int(pid))


def pass_estate(S, pid):
    pp, rng, w = S.pp, S.rng, S.world
    counties = np.flatnonzero(S.title_holder == pid)
    manors = np.flatnonzero((S.manor_holder == pid) & (S.manor_kind == NOBLE))
    if len(counties) == 0 and len(manors) == 0:
        return
    rec = S.peer.get(pid)
    house = S.house_by_hid.get(rec["h"]) if rec else None
    main = int(counties[0]) if len(counties) else int(S.manor_prov[manors[0]])
    law = _law_for(S, main, house)
    mage = law == "arcane"
    blood = heirs(S, pid, "primogeniture")
    order = heirs(S, pid, "agnatic") if law == "agnatic" else blood
    hp, hr = eligible(S, order, mage=mage)
    if mage and hr:                                  # the strongest of the blood, not the eldest
        k = int(np.argmax(pp.attune[hr] + 0.05 * pp.study[hr]))
        hp, hr = [hp[k]] + hp[:k] + hp[k + 1:], [hr[k]] + hr[:k] + hr[k + 1:]
    if mage and not hr:                              # no attuned child: the ablest pupil takes the chair
        near = np.flatnonzero(pp.alive & np.isin(pp.occ, MAGE_OCC) & (pp.prov == main) & (S.age >= 20)
                              & (pp.rank < 2))
        if len(near):
            r = int(near[np.argmax(pp.attune[near] + 0.05 * pp.study[near])])
            hp, hr = [int(pp.pid[r])], [r]
    if not hr:
        escheat(S, counties, manors, pid)
        return
    si = int(S.prov_owner[main])
    if law == "partible":
        kids = [c for c in (rec["ch"] if rec else []) if c in hp and not S.peer[c]["f"]]
        share = kids if len(kids) >= 2 else hp[:1]
    else:
        share = hp[:1]
    rows = {p_: r_ for p_, r_ in zip(hp, hr)}
    got = {}
    for j, p in enumerate(counties):
        heir = share[j % len(share)]
        if not _foreign_check(S, int(p), rows[heir]):
            continue
        give_county(S, p, rows[heir], "inheritance", quiet=True)
        got[int(p)] = heir
    for j, m in enumerate(manors):
        p = int(S.manor_prov[m])
        heir = got.get(p, share[j % len(share)])
        give_manor(S, m, rows[heir], "inheritance")
    if len(counties) and len(share) > 1:
        S.log.note("partition", f"The lands of {S.name(pid)} are divided among {len(share)} sons.", state=si)
    # whoever the law passed over keeps a claim
    if len(counties):
        first = share[0]
        passed = [c for c in blood if c != first and c not in share]
        bp, br = eligible(S, passed[:6], mage=mage)
        for c, r in list(zip(bp, br))[:2]:
            crec = S.peer[c]
            through_woman = law == "agnatic" and c not in order
            s = 0.55 if through_woman else 0.3
            if S.age[r] >= 16 and S.age[rows[first]] < 16:
                s += 0.15
            add_claim(S, c, "county", int(counties[0]), s,
                      "passed over as a woman's line" if through_woman else "a younger line")


def _foreign_check(S, p, row):
    """A county inherited by a lord who serves another crown: the liege may refuse him."""
    pp, rng = S.pp, S.rng
    si = int(S.prov_owner[p])
    if si < 0:
        return True
    h = house_of_row(S, row)
    home = h.realm if (h is not None and h.alive) else int(S.prov_owner[pp.prov[row]])
    ruler_of = next((j for j, s in enumerate(S.states) if s.alive and s.leader == int(pp.pid[row])), -1)
    if ruler_of >= 0:
        home = ruler_of
    if home == si or home < 0:
        return True
    st = S.states[si]
    p_refuse = 0.25 + 0.4 * st.authority + 0.3 * (home in st.wars)
    if rng.random() > p_refuse:
        return True                  # he does homage for it: a vassal of two crowns
    give_county(S, p, None, "escheat")
    add_claim(S, int(pp.pid[row]), "county", p, 0.8, "inheritance refused by the crown")
    S.log.note("title", f"{S.states[si].name} refuses {S.name(int(pp.pid[row]))} of {S.states[home].name} "
               f"his inheritance of {S.world.prov_names[p]}.", state=si, prov=p)
    return False


def escheat(S, counties, manors, pid):
    """No heir: land returns to the lord above."""
    pp = S.pp
    for p in counties:
        give_county(S, p, None, "escheat")
        S.log.note("title", f"{S.world.prov_names[int(p)]} escheats to the crown: {S.name(pid)} leaves no heir.",
                   prov=int(p), state=int(S.prov_owner[p]))
    for m in manors:
        p = int(S.manor_prov[m])
        si = int(S.prov_owner[p])
        st = S.states[si] if si >= 0 else None
        lord = int(S.title_holder[p])
        lr = pp.one(lord)
        if has_lords(st) and lr >= 0 and lord != pid:
            give_manor(S, m, lr, "escheat")
        elif st is not None and st.alive and st.gov == "Council":
            here = np.flatnonzero(pp.alive & (pp.prov == p) & (S.age >= 25) & (pp.rank < 2))
            if len(here):                           # a private estate with no heir is sold
                r = int(here[np.argmax(pp.wealth[here])])
                price = 0.4 * max(float(pp.wealth[r]), 0.0)
                pp.wealth[r] -= price
                st.cash += price
                give_manor(S, m, r, "purchase")
            else:
                S.manor_kind[m], S.manor_holder[m] = CROWN, -1
        else:
            S.manor_kind[m], S.manor_holder[m] = CROWN, -1


def houses_update(S, first=False):
    """Once a year: who holds what, who heads each house, what it can afford, whether it survives."""
    pp, P, w = S.pp, S.P, S.world
    n = pp.n
    alive = pp.alive
    age = S.age
    pop = np.bincount(pp.prov[alive], minlength=w.n_prov).astype(float)
    cnt_c = np.zeros(n)
    th = S.title_holder
    ok = np.flatnonzero(th >= 0)
    if len(ok):
        rows = pp.idx(th[ok])
        good = rows >= 0
        np.add.at(cnt_c, rows[good], 1)
    land = np.zeros(n)
    man_n = np.zeros(n)
    mm = np.flatnonzero((S.manor_kind == NOBLE) & (S.manor_holder >= 0))
    mrows = pp.idx(S.manor_holder[mm]) if len(mm) else np.zeros(0, np.int64)
    good = mrows >= 0
    if good.any():
        np.add.at(land, mrows[good], (S.manor_share[mm] * pop[S.manor_prov[mm]])[good])
        np.add.at(man_n, mrows[good], 1)
    rank = np.where(cnt_c >= 3, 4, np.where(cnt_c >= 1, 3, np.where(man_n >= 1, 2, np.where(pp.noble, 1, 0))))
    for st in S.states:
        if st.alive and st.leader >= 0:
            r = pp.one(st.leader)
            if r >= 0:
                rank[r] = 5
    pp.rank[:] = np.where(alive, rank, 0)
    S.land_of = land
    S.pop_prov = pop
    shire = {}
    if len(ok):
        free = pop * np.clip(1 - S.noble_share, 0, 1)
        hh_ = np.where(rows >= 0, pp.house[np.maximum(rows, 0)], -1)
        for p, hid in zip(ok.tolist(), hh_.tolist()):
            if hid >= 0:
                shire[hid] = shire.get(hid, 0.0) + float(free[p])
    # lords live off their rents; those who have lost their land must find something else
    lord = alive & (rank >= 2) & (rank < 5) & (age >= 16) & ~np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]])
    took = lord & (pp.occ != OCC["landlord"])
    pp.occ[took] = OCC["landlord"]
    pp.employer[took] = -1
    lost = alive & (pp.occ == OCC["landlord"]) & (rank < 2)
    pp.occ[lost] = OCC["idle"]
    # each house
    nb = np.flatnonzero(alive & pp.noble)
    order = nb[np.argsort(pp.house[nb], kind="stable")]
    hs = pp.house[order]
    cuts = np.flatnonzero(np.diff(hs)) + 1
    groups = dict(zip(hs[np.concatenate([[0], cuts])].tolist(), np.split(order, cuts))) if len(order) else {}
    wage = P["soldier_wage"] * S.cpi
    for h in S.houses:
        if not h.alive:
            continue
        if getattr(h, "levied", False) and h.revolt < 0 and not getattr(h, "mustered", False):
            stand_down(S, h)
        mem = groups.get(h.hid)
        if mem is None or len(mem) == 0:
            stand_down(S, h)
            h.alive = False
            h.ended = S.year
            if h.extinct < 0:
                h.extinct = S.year
            si = h.realm
            if 0 <= si < len(S.states) and S.states[si].alive:
                S.states[si].cash += max(h.cash, 0.0)
            h.cash = 0.0
            if getattr(h, "counties_ever", 0):
                S.log.note("extinct", f"{h.name} is extinct.", house=h.hid, state=si)
            continue
        h.lands = float(land[mem].sum())
        h.shire = shire.get(h.hid, 0.0)
        h.counties = int(cnt_c[mem].sum())
        h.rank = int(rank[mem].max())
        h.counties_ever = max(getattr(h, "counties_ever", 0), h.counties)
        score = rank[mem] * 100 + (~pp.female[mem]) * 10 + (age[mem] >= 16) * 20 + np.minimum(age[mem], 70) / 10
        hd = int(mem[np.argmax(score)])
        if int(pp.pid[hd]) != h.leader:
            h.leader = int(pp.pid[hd])
            S.remember(h.leader)
        cs = np.flatnonzero(th == h.leader)
        if len(cs):
            h.seat = int(cs[0])
        else:
            own = mm[good][np.isin(mrows[good], mem)] if good.any() else np.zeros(0, np.int64)
            if len(own):
                mine_h = own[mrows[good][np.isin(mrows[good], mem)] == hd]
                pick = mine_h if len(mine_h) else own
                h.seat = int(S.manor_prov[pick[np.argmax(S.manor_share[pick])]])
            else:
                h.seat = int(pp.prov[hd])
        h.realm = int(S.prov_owner[h.seat])
        males = mem[~pp.female[mem]]
        if len(males) == 0 and h.extinct < 0:
            h.extinct = S.year
            if h.counties_ever and S.year > S.P["start_year"] + 1:
                S.log.note("extinct", f"{h.name} dies out in the male line.", house=h.hid, state=h.realm)
        elif len(males) and h.extinct >= 0:
            h.extinct = -1
        # a house long without land sinks back into the commons
        if h.lands <= 0 and h.counties == 0 and h.rank < 5:
            if h.landless_since < 0:
                h.landless_since = S.year
            elif S.year - h.landless_since > 30 and not any(c["pid"] in S.peer and S.peer[c["pid"]]["h"] == h.hid
                                                            for c in S.claims):
                h.alive = False
                h.ended = S.year
                pp.noble[mem] = False
                pp.rank[mem] = 0
                continue
        else:
            h.landless_since = -1
        st = S.states[h.realm] if 0 <= h.realm < len(S.states) else None
        if first:
            h.levy_last = P["retinue_share"] * 0.16 * h.lands        # a first guess at the year's rents
        else:
            h.levy_last, h.levy_year = h.levy_year, 0.0
        k = 0
        if has_lords(st):
            k = int(h.levy_last * 0.95 / max(wage, 1e-6))
            if st.authority > 0.7:              # statutes against private armies
                k = int(k * max(0.2, (0.95 - st.authority) / 0.25))
        h.targets["soldier"] = k
        # the house purse is for the retinue; what it can't use goes to the head of the house
        spare = h.cash - max(2.0 * h.levy_last, 5.0)
        if spare > 0:
            h.cash -= spare
            pp.wealth[hd] += spare
        h.prestige = 0.9 * h.prestige + 0.1 * (h.rank + 0.02 * h.lands + 0.3 * float(pp.rep[hd]))
    # retainers follow the head of the house and live at its seat
    ret = np.flatnonzero(alive & (pp.occ == OCC["soldier"]) & (pp.employer >= 0) & (pp.levy < 0))
    if len(ret):
        kind = np.array([o.kind == "house" for o in S.orgs] + [False])
        ret = ret[kind[pp.employer[ret]]]
        for h in S.houses:
            if not h.alive:
                continue
            mine = ret[pp.employer[ret] == h.id]
            if len(mine) == 0:
                continue
            pp.patron[mine] = h.leader
            pp.loy_patron[mine] = np.maximum(pp.loy_patron[mine], 0.6)
            home = mine[(pp.active[mine] != 3) & (pp.prov[mine] != h.seat)] if not getattr(h, "mustered", False) \
                else mine[:0]
            if len(home):
                cx, cy = divmod(int(w.prov_capital[h.seat]), w.H)
                pp.prov[home], pp.x[home], pp.y[home] = h.seat, cx, cy


# ====================================================================== court
def council_houses(S, st):
    pp = S.pp
    rows = pp.idx(np.array(st.council, np.int64)) if st.council else np.zeros(0, np.int64)
    return {int(pp.house[r]) for r in rows if r >= 0}


LEVY_Q = 0.014          # fighting strength a lord can call out per person living on his land:
                        # able men (15%) x the share called (12%) x what a ploughman is worth in a fight (0.8)


def might(S, h):
    """What a house can put in the field: its retainers, its tenants, the shire levy of its counties."""
    pp = S.pp
    ret = retinue(S, h)
    ret = ret[pp.levy[ret] < 0]
    return (float((0.5 + pp.skill[ret, SK["martial"]]).sum())
            + LEVY_Q * (h.lands + 0.5 * getattr(h, "shire", 0.0)))


def crown_might(S, si):
    """The crown's paid soldiers (who have the guns, when there are guns) and its own tenants."""
    pp = S.pp
    st = S.states[si]
    sol = np.flatnonzero(pp.alive & (pp.occ == OCC["soldier"]) & (pp.employer == st.id) & (pp.levy < 0))
    paid = float((0.5 + pp.skill[sol, SK["martial"]]).sum()) * float(S.lever_arr("military")[si])
    pop = getattr(S, "pop_prov", None)
    if pop is None:
        return paid
    own = S.prov_owner == si
    royal = own & (S.title_house < 0)
    land = float((pop * S.crown_share)[own].sum()) + 0.5 * float((pop * np.clip(1 - S.noble_share - S.crown_share, 0, 1))[royal].sum())
    return paid + LEVY_Q * land


def forces(S, si):
    """(what the crown can put in the field by itself, what the houses of the realm can)."""
    return crown_might(S, si), sum(might(S, h) for h in S.houses if h.alive and h.realm == si)


def court(S):
    """Each house's loyalty to its crown, and the crown's slow contest with all of them."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    for si, st in enumerate(S.states):
        if not st.alive:
            continue
        lords = has_lords(st)
        r = pp.one(st.leader)
        regency = st.regent >= 0
        if regency:
            if r < 0 or S.age[r] >= 16:
                st.regent = -1
                regency = False
                if r >= 0:
                    S.log.note("accession", f"{st.ruler_title} {S.name(st.leader)} of {st.name} comes of age.", state=si)
            elif pp.one(st.regent) < 0:
                st.regent = pick_regent(S, si, r)
        mine = [h for h in S.houses if h.alive and h.realm == si]
        if not mine:
            continue
        on_council = council_houses(S, st)
        claims_on = {}
        for c in S.claims:
            if c["kind"] == "crown" and c["target"] == si and c["strength"] >= 0.35 and c["pid"] in S.peer:
                hid = S.peer[c["pid"]]["h"]
                claims_on[hid] = max(claims_on.get(hid, 0.0), c["strength"])
        for h in mine:
            hd = pp.one(h.leader)
            if hd < 0:
                continue
            tie = st.house >= 0 and S.year - h.allies.get(st.house, -999) < 30
            target = (0.52 + 0.15 * (h.hid == st.house) + 0.15 * tie + 0.12 * (h.hid in on_council)
                      - 0.08 * (h.rank >= 3 and h.hid not in on_council) + 0.2 * float(np.clip(st.legitimacy, -1, 1))
                      - 0.5 * h.grudge - 0.25 * claims_on.get(h.hid, 0.0) - 0.06 * float(np.clip(pp.amb[hd], -1, 2))
                      - 0.12 * regency - 0.1 * (pp.religion[hd] != st.religion)
                      - 0.2 * (st.persecutes == pp.religion[hd])
                      - 0.08 * min(w.T[st.capital, h.seat] / 60, 1.5) - 0.15 * min(st.arrears, 1.0))
            if not lords:
                target = 0.5 + 0.2 * float(np.clip(st.legitimacy, -1, 1)) - 0.5 * h.grudge
            h.loyalty = float(np.clip(h.loyalty + 0.3 * (target - h.loyalty), 0.0, 1.0))
            h.grudge *= 0.85
            pp.loy_state[hd] = h.loyalty
        if not lords or st.gov == "Warlord":
            continue
        # the crown's contest with its magnates
        crown, noble = forces(S, si)
        share = crown / max(crown + noble, 1e-9)
        st.force_share = share
        amb = float(pp.amb[r]) if r >= 0 else 0.0
        old = st.authority
        # where the balance of force says the crown's writ should run: a king with the guns and the
        # money can make his lords obey; one who must borrow their swords cannot
        reach = float(np.clip(1.15 * share + 0.05, 0.08, 0.95))
        st.auth_reach = reach
        if regency or r < 0:
            st.authority -= 0.015
        elif reach > st.authority + 0.04 and amb > -0.4 and rng.random() < 0.14 + 0.08 * float(np.clip(amb, -1, 1)):
            st.authority += 0.025           # a statute, a royal court, a tax the lords must pay: they resent each one
            for h in mine:
                if h.rank >= 3 and h.hid != st.house:
                    h.grudge += 0.08
        elif reach < st.authority - 0.06 and rng.random() < 0.2:
            st.authority -= 0.02
        st.authority = float(np.clip(st.authority, 0.05, 0.95))
        reached = st.__dict__.setdefault("auth_marks", {m for m in (0.4, 0.7) if old >= m})
        for mark, text, undone in ((0.7, "forbids its lords their private armies", "the lords keep armed men again"),
                                   (0.4, "brings the quarrels of its lords into the king's courts",
                                    "the lords settle their quarrels by the sword again")):
            if st.authority >= mark and mark not in reached:
                reached.add(mark)
                S.log.change(si, "policy", policy="crown authority", level=mark)
                S.log.note("reform", f"{st.name} {text}.", state=si)
            elif st.authority < mark - 0.08 and mark in reached:
                reached.discard(mark)
                S.log.change(si, "policy", policy="crown authority lost", level=mark)
                S.log.note("reform", f"In {st.name} the crown's grip slackens: {undone}.", state=si)


def sync_loyalty(S):
    """Lords and their retainers stand where their house stands."""
    pp = S.pp
    loy = np.full(len(S.orgs) + 1, -1.0)
    by_hid = {}
    for h in S.houses:
        if h.alive:
            loy[h.id] = h.loyalty
            by_hid[h.hid] = h.loyalty
    ret = np.flatnonzero(pp.alive & (pp.employer >= 0) & (pp.occ == OCC["soldier"]))
    if len(ret):
        l = loy[pp.employer[ret]]
        ok = l >= 0
        pp.loy_state[ret[ok]] = l[ok]
    lords = np.flatnonzero(pp.alive & (pp.rank >= 2) & (pp.rank < 5))
    for r in lords:
        v = by_hid.get(int(pp.house[r]))
        if v is not None:
            pp.loy_state[r] = v


def pick_regent(S, si, ruler_row):
    """A child rules through someone: the mother if she lives, else the greatest loyal lord."""
    pp = S.pp
    mo = S.kin_mother[ruler_row] if ruler_row >= 0 else -1
    if mo >= 0 and pp.alive[mo]:
        return int(pp.pid[mo])
    best, score = -1, -1e9
    for h in S.houses:
        if h.alive and h.realm == si and pp.one(h.leader) >= 0:
            s = h.loyalty + 0.02 * h.lands + 0.3 * h.counties
            if s > score and S.age[pp.one(h.leader)] >= 21:
                best, score = h.leader, s
    return best


def estates(S, si, why):
    """The crown asks its estates for money. They may grant it for a price, or refuse; a king may
    then take it anyway, and be remembered for it. Returns True if the tax may rise."""
    st = S.states[si]
    pp, rng = S.pp, S.rng
    if not has_lords(st) or st.gov == "Warlord" or st.authority >= 0.7:
        return True
    mine = [h for h in S.houses if h.alive and h.realm == si and h.rank >= 2]
    if not mine:
        return True
    st.estates_year = S.year
    wts = np.array([1.0 + h.counties + 0.01 * h.lands for h in mine])
    loyal = float(np.average([h.loyalty for h in mine], weights=wts))
    p = 0.15 + 0.6 * loyal + 0.2 * bool(st.wars) - 0.8 * max(0.0, st.tax_rate - 0.1)
    r = pp.one(st.leader)
    if rng.random() < p:
        st.authority = max(0.05, st.authority - 0.015)
        S.log.count("subsidy granted")
        S.log.change(si, "estates", granted=True, why=why)
        return True
    amb = float(pp.amb[r]) if r >= 0 else 0.0
    if amb > 0.4 and st.authority > 0.35 and st.regent < 0:
        for h in mine:
            h.grudge += 0.22
        st.authority = min(0.95, st.authority + 0.01)
        S.log.change(si, "estates", granted=False, imposed=True, why=why)
        S.log.note("estates", f"{st.ruler_title} {S.name(st.leader)} of {st.name} levies a tax his estates refused.",
                   state=si)
        return True
    S.log.change(si, "estates", granted=False, imposed=False, why=why)
    S.log.count("subsidy refused")
    return False


def grants(S):
    """Patronage: the crown rewards its servants with escheated counties, or keeps them; a crown
    short of money sells land to whoever can pay, which is how new men become gentlemen."""
    pp, rng, w = S.pp, S.rng, S.world
    for si, st in enumerate(S.states):
        if not has_lords(st):
            continue
        r = pp.one(st.leader)
        if r < 0:
            continue
        provs = np.flatnonzero((S.prov_owner == si) & (S.title_holder < 0))
        provs = provs[provs != st.capital]
        n_all = int((S.prov_owner == si).sum())
        keep = max(1, int((0.15 + 0.5 * st.authority) * n_all))      # how much the crown means to hold itself
        if len(provs) + 1 > keep and rng.random() < 0.35:
            p = int(provs[np.argmax(w.T[st.capital, provs])])         # the farthest is the hardest to hold
            cand = []
            if st.house >= 0:                     # an appanage for a younger son or brother of the king
                fam = np.flatnonzero(pp.alive & (pp.house == st.house) & ~pp.female & (S.age >= 18) & (pp.rank < 3)
                                     & (pp.pid != st.leader) & (pp.attune < S.P["mage_z"]))
                cand += [(int(x), 1.5 + 0.1 * float(pp.rep[x]), "an appanage") for x in fam]
            for pid in st.council + st.generals:
                x = pp.one(pid)
                if x >= 0 and pp.rank[x] < 3 and not pp.female[x] and pp.attune[x] < S.P["mage_z"]:
                    cand.append((int(x), 1.0 + 0.3 * float(pp.rep[x]) + 0.5 * float(pp.loy_state[x]), "service"))
            if cand:
                x, _, why = max(cand, key=lambda c: c[1] + rng.random() * 0.5)
                h = give_county(S, p, x, "grant", quiet=True)
                h.loyalty = max(h.loyalty, 0.8)
                S.log.note("title", f"{st.ruler_title} {S.name(st.leader)} grants {w.prov_names[p]} to "
                           f"{S.name(int(pp.pid[x]))} ({why}).", state=si, prov=p, house=h.hid)
        # The crown cannot farm every escheat itself. What it holds beyond its demesne goes, within a
        # few years, to the count of the place, to a servant who has earned it, or to whoever will
        # pay: which is how the nobility is renewed as the old lines fail (McFarlane's point: the
        # peerage survived only by recruitment).
        mix = S.P["land_mix"].get(st.gov, {})
        mine_m = np.flatnonzero((S.manor_kind == CROWN) & (S.prov_owner[S.manor_prov] == si))
        all_m = np.flatnonzero((S.manor_kind != FREE) & (S.prov_owner[S.manor_prov] == si))
        want = (mix.get("crown", 0.1) / max(1 - mix.get("free", 0.15), 0.1) + 0.06 + 0.2 * st.authority) * len(all_m)
        for _ in range(int(min(max(len(mine_m) - np.ceil(want), 0), 2))):
            outside = mine_m[S.manor_prov[mine_m] != st.capital]
            if len(outside) == 0 or rng.random() > 0.5:
                break
            m = int(rng.choice(outside))
            p = int(S.manor_prov[m])
            x, why = -1, ""
            cr = pp.one(int(S.title_holder[p])) if S.title_holder[p] >= 0 else -1
            hc = house_of_row(S, cr) if cr >= 0 else None
            servants = [pp.one(pid) for pid in st.council + st.generals]
            servants = [int(v) for v in servants if v >= 0 and pp.rank[v] < 3 and pp.attune[v] < S.P["mage_z"]
                        and not pp.female[v]]
            if hc is not None and hc.loyalty > 0.55 and rng.random() < 0.4:
                x, why = int(cr), "grant"
            elif servants and rng.random() < 0.55:
                x, why = int(rng.choice(servants)), "service"
            else:
                buyers = np.flatnonzero(pp.alive & (S.prov_owner[pp.prov] == si) & (S.age >= 25) & (S.age < 65)
                                        & (pp.wealth > 12 * S.cpi) & (pp.pid != st.leader) & (pp.rank < 3)
                                        & ~np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]]))
                if len(buyers):
                    x, why = int(buyers[np.argmax(pp.wealth[buyers])]), "purchase"
                    price = 0.4 * float(pp.wealth[x])
                    pp.wealth[x] -= price
                    st.cash += price
            if x < 0:
                continue
            new = house_of_row(S, x) is None
            h = give_manor(S, m, x, why)
            mine_m = mine_m[mine_m != m]
            if new:
                how = {"service": f"is given a manor in {w.prov_names[p]} for his service to the crown of {st.name}",
                       "purchase": f"buys a manor in {w.prov_names[p]} from the crown of {st.name}"}.get(
                           why, f"is granted a manor in {w.prov_names[p]}")
                S.log.note("ennobled", f"{S.name(int(pp.pid[x]))} {how}: {h.name} enters the gentry.", state=si,
                           house=h.hid)
        # selling crown land when the treasury is empty
        rev = max(getattr(st, "revenue_last", 1.0), 1.0)
        if st.cash < 0.1 * rev and rng.random() < 0.3:
            ms = np.flatnonzero((S.manor_kind == CROWN) & (S.prov_owner[S.manor_prov] == si)
                                & (S.manor_prov != st.capital))
            if len(ms):
                m = int(rng.choice(ms))
                p = int(S.manor_prov[m])
                buyers = np.flatnonzero(pp.alive & (S.prov_owner[pp.prov] == si) & (S.age >= 25) & (S.age < 65)
                                        & (pp.wealth > 30 * S.cpi) & ~np.isin(pp.occ, [OCC["mage"], OCC["apprentice"]])
                                        & (pp.pid != st.leader))
                if len(buyers):
                    b = int(buyers[np.argmax(pp.wealth[buyers])])
                    price = 0.5 * float(pp.wealth[b])
                    pp.wealth[b] -= price
                    st.cash += price
                    new = house_of_row(S, b) is None
                    h = give_manor(S, m, b, "purchase")
                    if new:
                        S.log.note("ennobled", f"{S.name(int(pp.pid[b]))} buys a manor in {w.prov_names[p]} from the "
                                   f"crown of {st.name}: {h.name} enters the gentry.", state=si, house=h.hid)
    refresh_rent_share(S)


def claims_update(S):
    """Claims fade, pass to heirs, and lapse when satisfied."""
    pp = S.pp
    out = []
    for c in S.claims:
        rec = S.peer.get(c["pid"])
        if rec is None:
            continue
        if rec["d"] >= 0:                       # the claim passes to the eldest living child
            kids = [k for k in rec["ch"] if k in S.peer and S.peer[k]["d"] < 0]
            if not kids:
                continue
            kids.sort(key=lambda k: (S.peer[k]["f"], S.peer[k]["bt"]))
            c = dict(c, pid=kids[0], strength=c["strength"] * 0.75)
        else:
            c["strength"] *= 0.985
        if c["strength"] < 0.15:
            continue
        if c["kind"] == "county":
            if int(S.title_holder[c["target"]]) == c["pid"]:
                continue
        elif c["kind"] == "crown":
            tgt = S.states[c["target"]]
            if not tgt.alive or tgt.leader == c["pid"] or tgt.gov not in ("Monarchy", "Junta", "Warlord", "Theocracy"):
                if not tgt.alive or tgt.leader == c["pid"]:
                    continue
                c["strength"] *= 0.97            # a crown that no longer exists is a fading memory
        out.append(c)
    out.sort(key=lambda c: -c["strength"])
    S.claims = out[:400]


# ====================================================================== marriage
def marry(S):
    """Noble houses marry for land and alliance: heirs and heiresses first, into the best house
    that will have them, across borders for the great."""
    pp, rng, w = S.pp, S.rng, S.world
    a = S.age
    alive = pp.alive
    sp = S.kin_spouse
    single = alive & pp.noble & ((pp.spouse < 0) | ~((sp >= 0) & alive[np.maximum(sp, 0)]))
    hids = np.array(list(S.house_by_hid), np.int64) if S.house_by_hid else np.zeros(0, np.int64)
    born = np.isin(pp.house, hids)
    M = np.flatnonzero(single & born & ~pp.female & (a >= 17) & (a <= 50) & ~np.isin(pp.occ, [OCC["clergy"]]))
    F = np.flatnonzero(single & born & pp.female & (a >= 15) & (a <= 34))
    if len(M) == 0 or len(F) == 0:
        return
    hm = [S.house_by_hid.get(int(x)) for x in pp.house[M]]
    hf = [S.house_by_hid.get(int(x)) for x in pp.house[F]]
    okm = np.array([h is not None and h.alive for h in hm])
    okf = np.array([h is not None and h.alive for h in hf])
    M, hm = M[okm], [h for h, o in zip(hm, okm) if o]
    F, hf = F[okf], [h for h, o in zip(hf, okf) if o]
    if len(M) == 0 or len(F) == 0:
        return
    # an heiress is the only child in line for her father's lands
    heiress = np.zeros(len(F), bool)
    for j, f in enumerate(F):
        fa = S.kin_father[f]
        if fa >= 0 and pp.rank[fa] >= 2:
            sib = np.flatnonzero(alive & (pp.father == pp.pid[fa]) & ~pp.female)
            heiress[j] = len(sib) == 0
    fprest = np.array([h.prestige for h in hf])
    frealm = np.array([h.realm for h in hf])
    fhid = np.array([h.hid for h in hf])
    taken = np.zeros(len(F), bool)
    ruling = {st.house: i for i, st in enumerate(S.states) if st.alive and st.house >= 0}
    order = np.argsort(-np.array([h.prestige + 0.5 * pp.rank[m] for h, m in zip(hm, M)]))
    for i in order:
        m, h = int(M[i]), hm[i]
        seek = 0.5 if pp.rank[m] >= 2 else 0.25          # heads and heirs marry; younger sons often can't
        if rng.random() > seek:
            continue
        great = h.rank >= 3
        ok = ~taken & (fhid != h.hid)
        ok &= (frealm == h.realm) | (great & (np.array([x.rank for x in hf]) >= 3))
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            continue
        score = (fprest[cand] + 1.5 * heiress[cand] - 0.6 * (pp.religion[F[cand]] != pp.religion[m])
                 - 0.03 * np.abs(a[F[cand]] - a[m] + 4) + rng.normal(0, 0.5, len(cand)))
        if h.hid in ruling:                         # a royal match abroad is worth more than one at home
            score += 0.8 * np.isin(fhid[cand], list(ruling)) * (fhid[cand] != h.hid)
        score -= 2.0 * np.array([S.year - h.feuds.get(int(x), -999) < 25 for x in fhid[cand]])
        # a house marries up if it can; the bride's house must not think him beneath her
        score -= 1.5 * np.maximum(0, fprest[cand] - h.prestige - 1.5)
        for j in cand[np.argsort(-score)][:4]:
            f = int(F[j])
            if close_kin(S, int(pp.pid[m]), int(pp.pid[f])):
                continue
            taken[j] = True
            wed(S, m, f, h, hf[j])
            break
    # a lord who finds no bride of his own rank by his mid-twenties marries money instead
    M2 = M[(pp.spouse[M] < 0) & (a[M] >= 24) & (pp.rank[M] >= 2)]
    if len(M2):
        free = np.flatnonzero(alive & pp.female & ~pp.noble & (pp.spouse < 0) & (a >= 16) & (a <= 28))
        fa = S.kin_father[free]
        dowry = np.where(fa >= 0, pp.wealth[np.maximum(fa, 0)], 0.0) + pp.wealth[free]
        used = set()
        for m in M2:
            if rng.random() > 0.5:
                continue
            cand = np.flatnonzero((pp.prov[free] == pp.prov[m]) & (pp.religion[free] == pp.religion[m]))
            cand = [int(c) for c in cand if int(c) not in used]
            if not cand:
                continue
            j = max(cand, key=lambda c: dowry[c])
            used.add(j)
            wed(S, int(m), int(free[j]), S.house_by_hid.get(int(pp.house[m])), None)


def wed(S, m, f, hm, hf):
    from .demography import _wed
    pp = S.pp
    _wed(S, np.array([f]), np.array([m]))
    pp.noble[f] = True
    pm, pf = int(pp.pid[m]), int(pp.pid[f])
    rm, rf = register(S, m), register(S, f)
    if pf not in rm["sp"]:
        rm["sp"].append(pf)
    if pm not in rf["sp"]:
        rf["sp"].append(pm)
    if hf is not None and hm is not None and hf.hid != hm.hid:
        hm.allies[hf.hid] = S.year
        hf.allies[hm.hid] = S.year
        if max(hm.rank, hf.rank) >= 3:
            S.marriages.append((int(S.year), pm, pf, hm.hid, hf.hid))
            S.log.change(hm.realm, "marriage", husband=pm, wife=pf, house_m=hm.hid, house_f=hf.hid)
            if hm.rank >= 5 or hf.rank >= 5:
                S.log.note("marriage", f"{S.name(pm)} marries {S.name(pf)}: {hm.name} and {hf.name} are now kin.",
                           state=hm.realm, house=hm.hid)


# ====================================================================== the crown
def accession_name(S, si, row):
    """Kings take a number: the third Aldric to rule is Aldric III."""
    st = S.states[si]
    rec = register(S, row)
    if st.gov not in ("Monarchy", "Theocracy", "Mage-ruled"):
        return 1
    g = rec["g"]
    k = st.regnal.get(g, 0) + 1
    st.regnal[g] = k
    rec["regnal"] = k
    return k


def crown_succession(S, si, prev):
    """Who wears the crown next. Returns (row, how, new_dynasty) or (-2, ...) if the realm passed
    into a union with another crown."""
    pp, rng, w = S.pp, S.rng, S.world
    st = S.states[si]
    law = st.law if st.law in ("primogeniture", "agnatic", "partible", "elective") else "primogeniture"
    if prev is None or prev < 0 or prev not in S.peer:
        return _acclaim(S, si, "acclaimed by the lords")
    blood = heirs(S, prev, "primogeniture")
    order = heirs(S, prev, "agnatic") if law == "agnatic" else blood
    hp, hr = eligible(S, order)
    if law == "elective":
        return _election(S, si, prev, hp, hr)
    if not hr:
        fam = np.flatnonzero(pp.alive & (pp.house == st.house) & (pp.attune < S.P["mage_z"])
                             & (~pp.female if law == "agnatic" else True))
        if len(fam):
            r = int(fam[np.lexsort((-S.age[fam], pp.female[fam]))][0])
            hp, hr = [int(pp.pid[r])], [r]
    if not hr:
        # the line has failed: those with blood through women press their case, and the lords choose
        bp, br = eligible(S, blood[:4])
        for c in bp[:2]:
            add_claim(S, c, "crown", si, 0.6, "nearest in blood when the male line failed")
        S.log.note("succession", f"The ruling line of {st.name} fails with {S.name(prev)}.", state=si)
        return _acclaim(S, si, "chosen by the lords when the line failed")
    heir, row = hp[0], hr[0]
    # rivals: the next in line, and anyone the law set aside
    rivals = []
    for c, r in list(zip(hp, hr))[1:3]:
        s = 0.3 + 0.2 * (S.age[r] >= 16 and S.age[row] < 16) + 0.15 * (not pp.female[r] and bool(pp.female[row]))
        rivals.append((c, s, "next in line"))
    if law == "agnatic":
        bp, br = eligible(S, [c for c in blood if c not in order][:4])
        for c, r in list(zip(bp, br))[:2]:
            rivals.append((c, 0.55, "nearer in blood, through a woman"))
    for c, s, why in rivals:
        add_claim(S, c, "crown", si, s, why)
    # an heir who already wears another crown
    other = next((j for j, o in enumerate(S.states) if o.alive and j != si and o.leader == heir), -1)
    if other >= 0:
        A = S.states[other]
        accept = 0.45 + 0.25 * (A.religion == st.religion) - 0.3 * min(w.T[A.capital, st.capital] / 60, 1.5) \
            + 0.2 * st.authority
        if rng.random() < accept:
            merge_realms(S, other, si, "inheritance")
            return -2, "union", False
        add_claim(S, heir, "crown", si, 0.9, "rightful heir, refused by the estates")
        S.log.note("succession", f"The estates of {st.name} refuse {A.ruler_title} {S.name(heir)} of {A.name}, "
                   f"their late ruler's heir.", state=si)
        local = [(c, r) for c, r in zip(hp, hr) if S.prov_owner[pp.prov[r]] == si]
        if local:
            return local[0][1], "chosen over a foreign heir", int(pp.house[local[0][1]]) != st.house
        return _acclaim(S, si, "chosen over a foreign heir")
    new_dyn = int(pp.house[row]) != st.house
    how = "succession"
    if new_dyn:
        how = "inherits through the female line"
        # an heir from abroad comes to take up the crown; his old house and the new one are kin
        old_h, new_h = S.house_by_hid.get(st.house), house_of_row(S, row)
        if old_h and new_h:
            new_h.allies[old_h.hid] = S.year
            old_h.allies[new_h.hid] = S.year
    return row, how, new_dyn


def _acclaim(S, si, how):
    """No heir: the greatest house of the realm takes the crown, and the next greatest resents it."""
    pp, w = S.pp, S.world
    st = S.states[si]
    mine = [h for h in S.houses if h.alive and h.realm == si and not h.mage and pp.one(h.leader) >= 0
            and S.age[pp.one(h.leader)] >= 16]
    if not mine:
        return -1, how, True
    score = lambda h: h.lands + 40.0 * h.counties - 0.5 * w.T[st.capital, h.seat] + 20 * h.loyalty
    mine.sort(key=score, reverse=True)
    win = mine[0]
    for h in mine[1:3]:
        if score(h) > 0.6 * score(win):
            add_claim(S, h.leader, "crown", si, 0.45, "a rival for the vacant crown")
            h.grudge += 0.2
    return pp.one(win.leader), how, True


def _election(S, si, prev, hp, hr):
    """Elective crowns (the Empire, Poland): the magnates choose among the late king's kin and
    themselves, and sell their votes for privileges."""
    pp, rng, w = S.pp, S.rng, S.world
    st = S.states[si]
    electors = [h for h in S.houses if h.alive and h.realm == si and h.rank >= 3 and pp.one(h.leader) >= 0]
    cands = [(r, 1.0 - 0.15 * k, "the late king's kin") for k, r in enumerate(hr[:3]) if S.age[r] >= 16]
    for h in sorted(electors, key=lambda h: -(h.lands + 40 * h.counties))[:3]:
        r = pp.one(h.leader)
        if S.age[r] >= 18 and all(r != c[0] for c in cands):
            cands.append((r, 0.7, "a magnate"))
    if not cands:
        return _acclaim(S, si, "acclaimed by the lords")
    votes = np.zeros(len(cands))
    for h in electors or [None]:
        wt = 1.0 + (h.counties if h else 0)
        pref = []
        for r, base, _ in cands:
            ch = house_of_row(S, r)
            tie = h is not None and ch is not None and (ch.hid == h.hid or S.year - h.allies.get(ch.hid, -999) < 30)
            pref.append(base + 0.8 * tie + 0.2 * float(pp.rep[r]) + rng.normal(0, 0.4))
        votes[int(np.argmax(pref))] += wt
    k = int(np.argmax(votes))
    row = cands[k][0]
    st.authority = max(0.05, st.authority - 0.03)          # every election is bought with privileges
    for j, (r, _, _) in enumerate(cands):
        if j != k and votes[j] > 0.5 * votes[k]:
            add_claim(S, int(pp.pid[r]), "crown", si, 0.4, "defeated in the election")
    return row, "elected by the magnates", int(pp.house[row]) != st.house


def merge_realms(S, a, b, how):
    """Two crowns on one head: realm b passes into realm a."""
    from . import politics
    pp = S.pp
    A, B = S.states[a], S.states[b]
    provs = np.flatnonzero(S.prov_owner == b)
    S.prov_owner[provs] = a
    emp = pp.alive & (pp.employer == B.id)
    pp.employer[emp] = A.id
    A.cash += max(B.cash, 0.0)
    A.debt += B.debt
    for pid, v in B.bonds.items():
        A.bonds[pid] = A.bonds.get(pid, 0.0) + v
    B.cash, B.debt, B.bonds = 0.0, 0.0, {}
    A.known |= B.known
    for h in S.houses:
        if h.alive and h.realm == b:
            h.realm = a
            h.loyalty = min(h.loyalty, 0.5)
    for e in list(B.wars):
        B.wars.discard(e)
        S.states[e].wars.discard(b)
    S.occupier[np.isin(S.occupier, [b])] = -1
    S.occupier[provs] = -1
    A.unions = getattr(A, "unions", []) + [(int(S.year), b, how)]
    B.alive = False
    B.ended = S.year
    B.united_with = a
    S.log.change(b, "end", reason=f"united with {A.name}")
    S.log.change(a, "union", other=b, how=how, provinces=[int(p) for p in provs])
    S.log.note("union", f"{B.name} passes to {A.ruler_title} {S.name(A.leader)} of {A.name} by {how}: "
               f"the two crowns are one.", state=a, other=b)
    S.refresh_state_arrays()


def on_accession(S, si, row, how, new_dyn):
    """Bookkeeping when a hereditary ruler takes the crown: the register, the regency."""
    pp = S.pp
    st = S.states[si]
    pid = int(pp.pid[row])
    rec = register(S, row)
    pp.noble[row] = True
    if house_of_row(S, row) is None or not house_of_row(S, row).alive:
        found_house(S, row, si, st.capital, "took the crown of " + st.name, new_id=True)
    _title_note(S, rec, "crown", si, how)
    st.regent = -1
    if S.age[row] < 16:
        st.regent = pick_regent(S, si, row)
        if st.regent >= 0:
            S.remember(st.regent)
            S.log.note("regency", f"{S.name(pid)}, a child of {int(S.age[row])}, succeeds in {st.name} under the "
                       f"regency of {S.name(st.regent)}.", state=si)


# ====================================================================== when the order is overturned
def abolish_titles(S, si, seize=False, why="revolution"):
    """A republic ends lordship: counts lose their counties and retinues; a commune takes the land too."""
    pp = S.pp
    st = S.states[si]
    provs = np.flatnonzero(S.prov_owner == si)
    for p in provs:
        pid = int(S.title_holder[p])
        if pid >= 0:
            add_claim(S, pid, "county", int(p), 0.5, "dispossessed by the " + why)
            give_county(S, p, None, why)
    if seize:
        ms = np.flatnonzero(np.isin(S.manor_prov, provs) & (S.manor_kind != FREE))
        S.manor_kind[ms] = FREE
        S.manor_holder[ms] = -1
    refresh_rent_share(S)
    for h in S.houses:
        if h.alive and h.realm == si:
            h.grudge += 0.5
            h.targets["soldier"] = 0


def attaint(S, house, si, why="treason"):
    """A house that rose and lost forfeits what it holds in the realm to the crown."""
    pp = S.pp
    if house is None:
        return
    mem = set(pp.pid[pp.alive & (pp.house == house.hid)].tolist())
    lost = 0
    for p in np.flatnonzero((S.prov_owner == si) & np.isin(S.title_holder, list(mem))):
        add_claim(S, int(S.title_holder[p]), "county", int(p), 0.45, "forfeited for " + why)
        give_county(S, p, None, "forfeiture")
        lost += 1
    ms = np.flatnonzero((S.manor_kind == NOBLE) & np.isin(S.manor_holder, list(mem)) & (S.prov_owner[S.manor_prov] == si))
    half = ms[: max(1, len(ms) // 2)] if len(ms) else ms
    S.manor_kind[half] = CROWN
    S.manor_holder[half] = -1
    refresh_rent_share(S)
    for h in S.houses:
        if h.alive and h.realm == si and S.year - h.allies.get(house.hid, -999) < 30:
            h.grudge += 0.12
    if lost:
        S.log.note("title", f"{house.name} is attainted for {why}: {lost} count{'y' if lost == 1 else 'ies'} "
                   f"forfeit to the crown of {S.states[si].name}.", state=si, house=house.hid)


def enfeoff(S, si, captain_rows, provs=None):
    """A conqueror gives the lands of those who opposed him to his own captains: new houses."""
    pp, rng = S.pp, S.rng
    st = S.states[si]
    own = np.flatnonzero(S.prov_owner == si) if provs is None else np.asarray(provs)
    ms = np.flatnonzero((S.manor_kind == NOBLE) & np.isin(S.manor_prov, own))
    caps = [int(r) for r in captain_rows if r >= 0 and pp.alive[r]]
    if not caps or len(ms) == 0:
        return
    k = 0
    for m in ms:
        old = pp.one(int(S.manor_holder[m]))
        oh = house_of_row(S, old) if old >= 0 else None
        if oh is not None and oh.loyalty > 0.55:
            continue                              # those who came over keep their land
        r = caps[k % len(caps)]
        k += 1
        give_manor(S, m, r, "conquest")
    for p in own:
        pid = int(S.title_holder[p])
        if pid >= 0:
            h = S.house_by_hid.get(int(S.title_house[p]))
            if h is None or h.loyalty <= 0.55:
                add_claim(S, pid, "county", int(p), 0.5, "dispossessed by conquest")
                give_county(S, p, None, "conquest")


# ====================================================================== lords in arms
def retinue(S, h):
    pp = S.pp
    return np.flatnonzero(pp.alive & (pp.employer == h.id) & (pp.occ == OCC["soldier"]))


LEVY_FROM = np.array([OCC["farmer"], OCC["idle"], OCC["servant"], OCC["laborer"], OCC["craftsman"]])


def _able(S):
    """Men who can be called out, grouped by province: (rows, bounds per province, taken so far)."""
    pp = S.pp
    able = np.flatnonzero(pp.alive & ~pp.female & (S.age >= 17) & (S.age <= 45) & (pp.levy < 0)
                          & (pp.active == 0) & (pp.party < 0) & (pp.employer < 0) & ~pp.noble
                          & np.isin(pp.occ, LEVY_FROM))
    S.rng.shuffle(able)
    able = able[np.argsort(pp.prov[able], kind="stable")]
    bounds = np.searchsorted(pp.prov[able], np.arange(S.world.n_prov + 1))
    return able, bounds, np.zeros(S.world.n_prov, np.int64)


def _call_out(S, org, quota, pool, leader, dest):
    pp, w = S.pp, S.world
    able, bounds, used = pool
    got = []
    for p in np.flatnonzero(quota >= 0.5):
        lo, hi = bounds[p] + used[p], bounds[p + 1]
        k = min(int(round(quota[p])), hi - lo)
        if k > 0:
            got.append(able[lo:lo + k])
            used[p] += k
    if not got:
        return np.zeros(0, np.int64)
    rows = np.concatenate(got)
    pp.levy[rows] = pp.occ[rows]
    pp.lx[rows], pp.ly[rows] = pp.x[rows], pp.y[rows]
    pp.occ[rows] = OCC["soldier"]
    pp.employer[rows] = org.id
    if leader >= 0:
        pp.patron[rows] = leader
        pp.loy_patron[rows] = np.maximum(pp.loy_patron[rows], 0.5)
    cx, cy = divmod(int(w.prov_capital[dest]), w.H)
    pp.prov[rows], pp.x[rows], pp.y[rows] = dest, cx, cy
    org.levied = True
    org.levy_n = getattr(org, "levy_n", 0) + len(rows)
    return rows


def raise_levy(S, houses, dest=None, zeal=1.0, pool=None):
    """Lords call out their tenants: about one able man in eight from their manors, and from the
    free villages of the counties they hold (the array of the shire). These are ploughmen with
    bills and bows, not soldiers: they cost little, fight worse than retainers, are missed at
    harvest, and go home when the fighting or the money is done."""
    pp, P, w = S.pp, S.P, S.world
    houses = [h for h in houses if h.alive and not getattr(h, "levied", False)]
    if not houses:
        return 0
    pool = pool or _able(S)
    n_able = np.diff(pool[1])
    mm = np.flatnonzero((S.manor_kind == NOBLE) & (S.manor_holder >= 0))
    rows = pp.idx(S.manor_holder[mm]) if len(mm) else np.zeros(0, np.int64)
    mh = np.where(rows >= 0, pp.house[np.maximum(rows, 0)], -1)
    total = 0
    for h in houses:
        quota = np.zeros(w.n_prov)
        mine = mm[mh == h.hid]
        np.add.at(quota, S.manor_prov[mine], S.manor_share[mine])
        cs = np.flatnonzero(S.title_house == h.hid)
        quota[cs] += 0.5 * np.clip(1 - S.noble_share[cs], 0, 1)
        z = zeal(h) if callable(zeal) else zeal
        h.levy_n = 0
        got = _call_out(S, h, quota * n_able * P["levy_rate"] * z, pool, h.leader, h.seat if dest is None else dest)
        h.levied = True
        total += len(got)
    return total


def send_home(S, rows):
    pp, w = S.pp, S.world
    if len(rows) == 0:
        return
    pp.occ[rows] = pp.levy[rows]
    pp.levy[rows] = -1
    pp.employer[rows] = -1
    pp.party[rows] = -1
    pp.active[rows] = 0
    pp.x[rows], pp.y[rows] = pp.lx[rows], pp.ly[rows]
    pp.prov[rows] = np.maximum(w.prov_map[pp.lx[rows], pp.ly[rows]], 0)


def stand_down(S, org):
    """The levy goes home to its fields."""
    pp = S.pp
    org.levied = False
    org.levy_n = 0
    rows = np.flatnonzero(pp.alive & (pp.employer == org.id) & (pp.levy >= 0))
    send_home(S, rows)
    return len(rows)


def tick(S):
    """Each season the crown pays the lords it has called out, and levies nobody can feed melt away
    (most medieval campaigns ended when the money did, not when the enemy was beaten)."""
    pp = S.pp
    lev = np.flatnonzero(pp.alive & (pp.levy >= 0))
    if len(lev) == 0:
        return
    lost = pp.employer[lev] < 0                   # their lord's house is gone, or they were let go
    if lost.any():
        send_home(S, lev[lost])
        lev = lev[~lost]
    keep = S.P["levy_pay"] * float(S.occ_wage[OCC["soldier"]]) / S.TPY
    cnt = np.bincount(pp.employer[lev], minlength=len(S.orgs))
    for oid in np.flatnonzero(cnt):
        o = S.orgs[oid]
        mine = lev[pp.employer[lev] == oid]
        if not o.alive or o.kind not in ("house", "state"):
            send_home(S, mine)
            continue
        bill = cnt[oid] * keep
        if o.kind == "house" and getattr(o, "mustered", False) and o.revolt < 0 and 0 <= o.realm < len(S.states):
            st = S.states[o.realm]
            if st.alive and st.cash > 0:
                sub = min(bill, 0.25 * st.cash)
                st.cash -= sub
                o.cash += sub
        if o.cash < 0.5 * bill:
            k = max(1, int(0.35 * len(mine)))
            send_home(S, mine[:k])
            o.levy_n = max(0, getattr(o, "levy_n", 0) - k)


def muster(S, si, on=True):
    """The realm goes to war. The crown calls out its own tenants (or, where there are no lords,
    the militia of its towns and villages); loyal lords bring their retainers and their levies
    to the host, the more of them the more they love the king. Afterwards everyone goes home."""
    pp, w, P = S.pp, S.world, S.P
    st = S.states[si]
    mine = [h for h in S.houses if h.alive and h.realm == si and h.revolt < 0]
    cx, cy = divmod(int(w.prov_capital[st.capital]), w.H)
    if not on:
        stand_down(S, st)
        for h in mine:
            stand_down(S, h)
            h.mustered = False
            ret = retinue(S, h)
            ret = ret[pp.active[ret] != 3]
            if len(ret):
                sx, sy = divmod(int(w.prov_capital[h.seat]), w.H)
                pp.prov[ret], pp.x[ret], pp.y[ret] = h.seat, sx, sy
        return
    pool = _able(S)
    lords = has_lords(st)
    # levies that have melted away since the last summons can be called again
    out = np.flatnonzero(pp.alive & (pp.levy >= 0))
    send_home(S, out[pp.employer[out] < 0])
    out = out[pp.employer[out] >= 0]
    n_out = np.bincount(pp.employer[out], minlength=len(S.orgs))
    for o in [st] + mine:
        if getattr(o, "levied", False) and n_out[o.id] == 0:
            o.levied = False
    back = out[pp.employer[out] == st.id]
    pp.prov[back], pp.x[back], pp.y[back] = st.capital, cx, cy
    if not getattr(st, "levied", False):
        n_able = np.diff(pool[1])
        own = S.prov_owner == si
        if lords:
            quota = S.crown_share * own + 0.5 * np.clip(1 - S.noble_share - S.crown_share, 0, 1) * (own & (S.title_house < 0))
        else:
            quota = 0.6 * own
        quota = quota * n_able * P["levy_rate"]
        keep = P["levy_pay"] * float(S.occ_wage[OCC["soldier"]]) / S.TPY
        afford = max(0.0, st.cash + 0.5 * getattr(st, "revenue_last", 0.0)) / max(2 * keep, 1e-9)
        if quota.sum() > afford:
            quota *= afford / quota.sum()
        st.levy_n = 0
        _call_out(S, st, quota, pool, st.leader, st.capital)
        st.levied = True
    for h in mine:
        if not lords or h.loyalty <= 0.3:
            h.mustered = False
            continue
        if not getattr(h, "levied", False):
            raise_levy(S, [h], dest=st.capital, zeal=float(np.clip(h.loyalty, 0.3, 1.0)), pool=pool)
        ret = retinue(S, h)
        ret = ret[pp.active[ret] != 3]
        own_men = ret[pp.levy[ret] < 0]
        go = np.concatenate([own_men[: int(len(own_men) * 0.7)], ret[pp.levy[ret] >= 0]])
        pp.prov[go], pp.x[go], pp.y[go] = st.capital, cx, cy
        h.mustered = True


def private_wars(S):
    """Where the crown is weak, lords settle their claims on each other by the sword (the feuds of
    the Percies and Nevilles, the Fehden of the Empire)."""
    pp, rng, w = S.pp, S.rng, S.world
    from .conflict import battle
    for c in S.claims:
        if c["kind"] != "county" or c["strength"] < 0.3:
            continue
        p = c["target"]
        si = int(S.prov_owner[p])
        if si < 0:
            continue
        st = S.states[si]
        if not has_lords(st) or st.authority >= 0.4:
            continue
        r = pp.one(c["pid"])
        if r < 0 or S.age[r] < 18:
            continue
        hc = house_of_row(S, r)
        hd = S.house_by_hid.get(int(S.title_house[p]))
        if hc is None or hd is None or not hc.alive or not hd.alive or hc.hid == hd.hid or hc.realm != si:
            continue
        if hc.revolt >= 0 or hd.revolt >= 0 or getattr(hc, "mustered", False) or getattr(hd, "mustered", False):
            continue
        sa, sb = might(S, hc), might(S, hd)
        if sa < 3 or sa < 0.8 * sb or rng.random() > 0.12 * (1 + float(pp.amb[r])):
            continue
        pool = _able(S)
        raise_levy(S, [hc], dest=p, pool=pool)
        raise_levy(S, [hd], dest=p, pool=pool)
        A, B = retinue(S, hc), retinue(S, hd)
        if len(A) == 0:
            stand_down(S, hc)
            stand_down(S, hd)
            continue
        cx, cy = divmod(int(w.prov_capital[p]), w.H)
        pp.prov[A], pp.x[A], pp.y[A] = p, cx, cy
        hc.feuds[hd.hid] = S.year
        hd.feuds[hc.hid] = S.year
        if len(B):
            pp.prov[B], pp.x[B], pp.y[B] = p, cx, cy
            la, lb, ba, bb = battle(S, p, A, B, None, None, "feud", org=hc.id, kind="skirmish")
        else:
            ba, bb = False, True
        if bb and not ba:
            old = int(S.title_holder[p])
            give_county(S, p, r, "the sword", quiet=True)
            if old >= 0:
                add_claim(S, old, "county", p, 0.6, "driven out in a private war")
            c["strength"] = 0.0
            S.log.change(si, "feud", prov=p, winner=hc.hid, loser=hd.hid)
            S.log.note("feud", f"{hc.name} takes {w.prov_names[p]} from {hd.name} by force of arms.", state=si,
                       prov=p, house=hc.hid)
            if st.authority > 0.2 and rng.random() < st.authority:
                hc.grudge += 0.2                 # the king fines the victor for breaking his peace
        else:
            c["strength"] *= 0.6
            S.log.change(si, "feud", prov=p, winner=hd.hid, loser=hc.hid)
        for grp, hh in ((A, hc), (B, hd)):
            stand_down(S, hh)
            grp = grp[pp.alive[grp] & (pp.occ[grp] == OCC["soldier"])]
            sx, sy = divmod(int(w.prov_capital[hh.seat]), w.H)
            pp.prov[grp], pp.x[grp], pp.y[grp] = hh.seat, sx, sy


def revolts(S):
    """A magnate who no longer trusts the crown, with men of his own and friends who feel the
    same, rises: for a rival claimant, for a charter of liberties, or for a crown of his own."""
    pp, P, rng, w = S.pp, S.P, S.rng, S.world
    q = 0.5 + pp.skill[:, SK["martial"]]
    for si, st in enumerate(S.states):
        if not has_lords(st):
            continue
        mine = [h for h in S.houses if h.alive and h.realm == si and pp.one(h.leader) >= 0]
        if any(h.revolt >= 0 for h in mine):
            continue                              # one war among the lords at a time
        great = [h for h in mine if h.rank >= 3 and h.leader != st.leader and h.loyalty < 0.3]
        if not great:
            continue
        crown = crown_might(S, si)
        loyal = sum(might(S, h) * h.loyalty for h in mine if h.loyalty >= 0.45)
        weak = 0.12 * (st.regent >= 0) + 0.1 * (st.legitimacy < 0) + 0.08 * bool(st.wars) + 0.1 * (st.arrears > 0.3)
        great.sort(key=lambda h: h.loyalty)
        for h in great:
            hd = pp.one(h.leader)
            if S.age[hd] < 18:
                continue
            league = [h] + [o for o in mine if o is not h and o.loyalty < 0.4 and o.leader != st.leader
                            and (S.year - o.allies.get(h.hid, -999) < 30 or o.loyalty < 0.22)]
            own = sum(might(S, o) for o in league)
            ratio = own / max(crown + loyal, 1.0)
            p = P["noble_revolt"] * (0.05 + 0.5 * (0.3 - h.loyalty) + 0.06 * float(np.clip(pp.amb[hd], -1, 2)) + weak)
            if ratio < 0.3:
                p *= 0.15
            elif ratio < 0.6:
                p *= 0.5
            if rng.random() > p:
                continue
            rise(S, si, h, league)
            break


def rise(S, si, h, league):
    pp, rng, w = S.pp, S.rng, S.world
    st = S.states[si]
    hd = pp.one(h.leader)
    # whose cause? a claimant to the crown if one can be found, else liberties, else independence
    pret, best = -1, 0.0
    hids = {o.hid for o in league}
    for c in S.claims:
        if c["kind"] != "crown" or c["target"] != si or c["strength"] < 0.3:
            continue
        r = pp.one(c["pid"])
        if r < 0 or c["pid"] == st.leader:
            continue
        ch = int(pp.house[r])
        s = c["strength"] + 0.5 * (ch in hids) + 0.15 * (ch == st.house)
        if ch not in hids and ch != st.house and not any(S.year - o.allies.get(ch, -999) < 30 for o in league):
            continue
        if s > best:
            pret, best = c["pid"], s
    far = w.T[st.capital, h.seat] > 32
    if pret >= 0:
        goal, claim = "seize", "the crown"
    elif far and h.counties >= 2 and st.authority < 0.5 and rng.random() < 0.5:
        goal, claim = "secede", "a crown of their own"
    else:
        goal, claim = "privileges", "a charter of liberties"
    nm = {"seize": f"the party of {S.name(pret)}" if pret >= 0 else f"the rising of {h.name}",
          "secede": f"the revolt of {h.name}", "privileges": f"the league of {h.name}"}[goal]
    b = S.add_org(Band, kind="band", name=nm, goal=goal, prov=int(h.seat), target=si, leader=h.leader, claim=claim)
    b.started_tick = S.tick
    b.noble = True
    b.houses = [o.hid for o in league]
    b.pretender = int(pret)
    b.cash = sum(max(o.cash, 0.0) for o in league) * 0.5
    pool = _able(S)
    for o in league:
        o.cash *= 0.5
        if getattr(o, "mustered", False):        # he takes the men he brought to the king's host home with him
            o.mustered = False
        else:
            stand_down(S, o)
            raise_levy(S, [o], pool=pool)
        # a lord who rises puts his own fortune behind it
        lead = pp.one(o.leader)
        if lead >= 0 and pp.wealth[lead] > 0:
            put = 0.5 * float(pp.wealth[lead])
            pp.wealth[lead] -= put
            o.cash += put
        o.revolt = b.id
        ret = retinue(S, o)
        pp.party[ret] = b.id
        pp.active[ret] = 3
        cx, cy = divmod(int(w.prov_capital[o.seat]), w.H)
        pp.prov[ret], pp.x[ret], pp.y[ret] = o.seat, cx, cy
        lead = pp.one(o.leader)
        if lead >= 0:
            pp.party[lead] = b.id
    S.refresh_state_arrays()
    n = int((pp.party == b.id).sum())
    b.peak = n
    if n < 6:                               # he calls, and too few come: the thing is dropped before it starts
        m = np.flatnonzero(pp.party == b.id)
        pp.party[m] = -1
        pp.active[m] = 0
        for o in league:
            o.revolt = -1
            stand_down(S, o)
            o.grudge = max(0.0, o.grudge - 0.1)
        b.alive = False
        b.ended = S.year
        b.outcome = "stillborn"
        b.goal = "loot"
        S.refresh_state_arrays()
        return
    S.log.act("uprising", int(h.seat), n=n, org=b.id, actor=h.leader)
    others = f" with {len(league) - 1} other house{'s' if len(league) != 2 else ''}" if len(league) > 1 else ""
    cause = f"for {S.name(pret)}'s claim to the crown" if goal == "seize" else f"for {claim}"
    S.log.change(si, "noble_revolt", band=b.id, houses=b.houses, goal=goal, pretender=int(pret))
    S.log.note("rising", f"{style(S, h.leader)} rises against {st.ruler_title} {S.name(st.leader)} of {st.name}"
               f"{others}, {cause}.", org=b.id, state=si, house=h.hid)


def end_revolt(S, b, how):
    """Called when a band of lords wins, settles or is broken."""
    pp = S.pp
    si = b.target
    st = S.states[si] if 0 <= si < len(S.states) else None
    for hid in getattr(b, "houses", []):
        h = S.house_by_hid.get(hid)
        if h is None:
            continue
        h.revolt = -1
        stand_down(S, h)
        if how == "crushed" and st is not None and st.alive:
            attaint(S, h, si)
            h.loyalty = 0.35
            h.grudge = 0.3
            st.authority = float(min(0.95, st.authority + 0.03))      # nothing teaches obedience like a broken rising
        elif how == "charter":
            h.loyalty = 0.5
            h.grudge = 0.0
        elif how == "took power":
            h.loyalty = 0.85
            h.grudge = 0.0


def settle(S):
    """A league risen for its liberties can be bought off with a charter: the crown gives up
    authority, the lords go home (Magna Carta 1215, the Golden Bull of 1222, the Fronde's end)."""
    pp, rng = S.pp, S.rng
    from .conflict import fighters, strength, loyal_soldiers, dissolve
    for b in S.bands:
        if not b.alive or not getattr(b, "noble", False) or b.goal != "privileges":
            continue
        si = b.target
        st = S.states[si]
        if not st.alive:
            dissolve(S, b, "irrelevant")
            continue
        if S.tick - b.started_tick < S.TPY:
            continue
        fs = fighters(S, b.id)
        es, _ = strength(S, loyal_soldiers(S, si), si)
        eb, _ = strength(S, fs, None)
        r = pp.one(st.leader)
        stubborn = float(pp.amb[r]) - float(pp.A[r]) if r >= 0 else 0.0
        hard_pressed = eb > 0.6 * es or bool(st.wars) or st.cash <= 0 or len(b.held) >= 2
        if hard_pressed and rng.random() < 0.5 - 0.1 * stubborn:
            st.authority = max(0.05, st.authority - 0.15)
            st.tax_rate = max(0.04, st.tax_rate - 0.01)
            b.outcome = "charter"
            S.log.change(si, "charter", band=b.id, houses=list(getattr(b, "houses", [])))
            S.log.note("charter", f"{st.ruler_title} {S.name(st.leader)} of {st.name} grants a charter of liberties "
                       f"to {b.name}; the lords lay down their arms.", state=si, org=b.id)
            dissolve(S, b, "charter")
