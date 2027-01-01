"""Technology that nobody scripted.

Every technology is a combination of things already known (W. Brian Arthur). The world starts with
a vocabulary of materials, principles and mechanisms. Inventors try combinations of what their
realm knows, steered by what is expensive or painful right now (dear fuel, dear labor, war,
plague, mages wrecking machines: induced innovation). Whether a combination works is fixed for
the world, so two realms can find the same thing independently once the pieces exist in both
(multiple discovery). Each invention changes a few 'levers' (farm yields, transport costs, gun
lethality...) and becomes a new piece for later combinations, so the frontier grows outward
(Stuart Kauffman's adjacent possible). Levers rise with diminishing returns toward a ceiling."""

import hashlib

import numpy as np

LEVERS = ["farm", "mine", "industry", "transport_land", "transport_water", "health", "info",
          "military", "firearms", "prospecting", "education", "magic_resistance"]
LV = {k: i for i, k in enumerate(LEVERS)}

ADJ = {"farm": ["improved", "seed", "rotary", "threshing", "drained", "fertilized"],
       "mine": ["deep-shaft", "pumping", "blasting", "pit"],
       "industry": ["mechanical", "powered", "spinning", "rolling", "interchangeable", "continuous"],
       "transport_land": ["sprung", "tracked", "metalled", "iron-railed"],
       "transport_water": ["paddle", "iron-hulled", "screw", "canal"],
       "health": ["sanitary", "inoculated", "antiseptic", "boiled", "quarantine"],
       "info": ["semaphore", "printed", "signal", "wired", "postal"],
       "military": ["drilled", "massed", "fortified", "explosive"],
       "firearms": ["rifled", "breech-loading", "percussion", "repeating"],
       "prospecting": ["surveying", "assaying", "geological"],
       "education": ["graded", "lettered", "standard"],
       "magic_resistance": ["warded", "grounded", "shielded", "lead-lined", "cold-iron"]}
DEVICE = {"farm": ["drill", "reaper", "plough", "fertilizer", "harrow", "seed"],
          "mine": ["pump", "hoist", "charge", "shaft", "drill"],
          "industry": ["engine", "frame", "press", "furnace", "loom", "lathe"],
          "transport_land": ["carriage", "locomotive", "road", "wagon"],
          "transport_water": ["steamer", "clipper", "lock", "hull"],
          "health": ["vaccine", "sewer", "tincture", "dispensary", "lancet"],
          "info": ["telegraph", "press", "semaphore", "post", "gazette"],
          "military": ["cannon", "fortress", "drill", "mortar"],
          "firearms": ["rifle", "carbine", "revolver", "shell", "cartridge"],
          "prospecting": ["survey", "assay", "theodolite", "core"],
          "education": ["school", "primer", "lecture hall"],
          "magic_resistance": ["ward", "charm", "cage", "grounding", "talisman"]}
CAPS = {"farm": 5.0, "mine": 6.0, "industry": 25.0, "transport_land": 8.0, "transport_water": 6.0, "health": 6.0,
        "info": 6.0, "military": 6.0, "firearms": 5.0, "prospecting": 4.0, "education": 2.0, "magic_resistance": 5.0}

# name, tier, affinities, needs
BASE = [
    ("wood", 0, {"industry": 0.3, "transport_water": 0.4}, ()),
    ("stone", 0, {"military": 0.4, "transport_land": 0.3}, ()),
    ("iron", 0, {"industry": 0.6, "military": 0.4, "farm": 0.3}, ("iron",)),
    ("copper", 0, {"industry": 0.3, "info": 0.4}, ()),
    ("glass", 0, {"health": 0.3, "info": 0.3, "industry": 0.2}, ()),
    ("coal", 0, {"industry": 0.7, "transport_land": 0.3}, ("coal",)),
    ("saltpeter", 0, {"firearms": 0.6, "mine": 0.4, "farm": 0.2}, ()),
    ("wool", 0, {"industry": 0.5}, ()),
    ("clay", 0, {"industry": 0.2, "health": 0.2}, ()),
    ("leverage", 0, {"industry": 0.3, "mine": 0.3, "transport_land": 0.2}, ()),
    ("fire", 0, {"industry": 0.4, "health": 0.2, "military": 0.2}, ()),
    ("water power", 0, {"industry": 0.6, "mine": 0.3}, ()),
    ("wind", 0, {"transport_water": 0.6, "farm": 0.2}, ()),
    ("geometry", 0, {"military": 0.3, "prospecting": 0.3, "transport_land": 0.3}, ()),
    ("accounting", 0, {"info": 0.5, "education": 0.3}, ()),
    ("herbalism", 0, {"health": 0.7, "farm": 0.2}, ()),
    ("writing", 0, {"info": 0.5, "education": 0.6}, ()),
    ("astronomy", 0, {"transport_water": 0.4, "prospecting": 0.3}, ()),
    ("wheel", 0, {"transport_land": 0.6, "industry": 0.2}, ()),
    ("gear", 0, {"industry": 0.6, "mine": 0.2}, ()),
    ("plow", 0, {"farm": 0.8}, ()),
    ("loom", 0, {"industry": 0.7}, ()),
    ("bellows", 0, {"industry": 0.4, "mine": 0.3}, ()),
    ("mill", 0, {"industry": 0.5, "farm": 0.3}, ()),
    ("cart", 0, {"transport_land": 0.7}, ()),
    ("sail", 0, {"transport_water": 0.8}, ()),
    ("forge", 0, {"industry": 0.5, "military": 0.3}, ()),
    ("crop rotation", 1, {"farm": 0.9}, ()),
    ("printing press", 1, {"info": 0.6, "education": 0.7}, ()),
    ("musket", 1, {"firearms": 0.8, "military": 0.5}, ()),
    ("lodestone", 1, {"magic_resistance": 0.6, "transport_water": 0.3, "prospecting": 0.2}, ()),
    ("pump", 1, {"mine": 0.7, "health": 0.2}, ()),
    ("boiler", 1, {"industry": 0.6, "transport_land": 0.3, "transport_water": 0.3}, ("coal",)),
    ("lens", 1, {"health": 0.4, "prospecting": 0.3, "military": 0.2}, ()),
    ("drainage", 1, {"farm": 0.6, "health": 0.4}, ()),
    ("ward-craft", 1, {"magic_resistance": 0.9}, ()),
]


def _hash01(*parts):
    key = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") / 2 ** 64


def _the(item):
    """Base vocabulary reads without an article ('geometry'); inventions take one ('the rifled musket')."""
    return item["name"] if item["base"] else "the " + item["name"]


def setup(S):
    S.items = []      # every item known to the world: base vocabulary, then inventions
    for name, tier, aff, needs in BASE:
        v = np.zeros(len(LEVERS))
        for k, x in aff.items():
            v[LV[k]] = x
        S.items.append(dict(name=name, noun=name, tier=tier, aff=v, needs=set(needs), base=True))
    S.pair_item = {}  # (a, b) -> item id once invented anywhere
    S.inventions = []
    for st in S.states:
        new_state(S, st)


def new_state(S, st, parent=None):
    if parent is not None:
        st.known = set(parent.known)
        st.levers = dict(parent.levers)
    else:
        st.known = set(range(len(BASE)))
        st.levers = {k: 1.0 for k in LEVERS}


def needs_vector(S, si):
    """What hurts in this realm right now: that's where inventors look (induced innovation:
    dear labor and cheap coal pushed Britain to machines, Robert Allen argues). Each pressure is
    capped so no single shortage monopolizes everyone's attention."""
    st = S.states[si]
    provs = S.prov_owner == si
    need = np.full(len(LEVERS), 0.25)
    pr = S.price[provs].mean(0) if provs.any() else S.price.mean(0)
    base = np.array([S.P["base_price"][g] for g in ("food", "fuel", "iron", "goods")]) * S.cpi
    rel = pr / base
    pop = max(float(S.pop_prov[provs].sum()), 1.0) if provs.any() else 1.0
    need[LV["farm"]] += min(1.5, 1.2 * max(0, rel[0] - 1)) + min(1.0, 150 * S.famine_deaths[provs].sum() / pop)
    need[LV["industry"]] += 0.3 + min(1.5, 0.8 * max(0, rel[3] - 1))
    need[LV["mine"]] += min(1.5, 0.6 * max(0, rel[2] - 1) + 0.5 * max(0, rel[1] - 1))
    if provs.sum() > 1:
        need[LV["transport_land"]] += 0.2 + min(1.5, 2.0 * float(np.std(np.log(np.maximum(S.price[provs, 0], 1e-6)))))
    need[LV["transport_water"]] += 0.3
    need[LV["health"]] += 0.5
    if provs.any():
        need[LV["health"]] += 0.6 * float((S.epidemic[provs] > 1).mean())
        need[LV["info"]] += 0.6 * max(0, 0.6 - float(S.control[provs].mean()))
    need[LV["military"]] += 0.8 * bool(st.wars) + 0.4 * getattr(st, "unrest_level", 0)
    need[LV["firearms"]] += 0.6 * bool(st.wars)
    need[LV["prospecting"]] += min(1.0, 0.3 * max(0, rel[2] - 1.5))
    need[LV["education"]] += 0.2 * st.schooling
    need[LV["magic_resistance"]] += min(1.0, 0.5 * sum(st.magic_damage[-5:]))
    return need


def has_resource(S, si, res):
    w = S.world
    k = {"iron": 0, "coal": 1}[res]
    if ((S.prov_owner[w.dep_prov] == si) & w.dep_known & (w.dep_kind == k)).any():
        return True
    provs = S.prov_owner == si
    g = 2 if res == "iron" else 1
    return bool(provs.any()) and S.price[provs, g].mean() < 3 * S.P["base_price"]["iron" if res == "iron" else "fuel"]


def yearly(S):
    from .config import OCC
    pp, P, rng = S.pp, S.P, S.rng
    # professional researchers, and the tinkering artisans and masters with a knack for it
    # (Joel Mokyr's 'upper-tail' craftsmen: most early inventors were not scientists)
    prof = pp.alive & np.isin(pp.occ, [OCC["technologist"], OCC["scholar"]])
    tinker = pp.alive & np.isin(pp.occ, [OCC["craftsman"], OCC["owner"], OCC["laborer"]]) \
        & (pp.ingen > 1.0) & (pp.edu >= 2)
    researcher = prof | tinker
    qual = np.clip(0.5 + 0.3 * pp.iq + 0.3 * pp.ingen + pp.edu / 20, 0.1, 3)
    funded = np.where(prof, np.where(pp.employer >= 0, 1.0, 0.4), 0.25)
    for si, st in enumerate(S.states):
        if not st.alive:
            continue
        mine = researcher & (S.prov_owner[pp.prov] == si)
        q = float((qual * funded)[mine].sum())
        if q <= 0:
            continue
        # more researchers help, but with diminishing returns: they duplicate each other's work and
        # fish in the same pond (Charles Jones's semi-endogenous growth; 'stepping on toes')
        attempts = rng.poisson(P["invention_rate"] * 3.0 * q ** 0.7)
        if attempts == 0:
            continue
        need = needs_vector(S, si)
        usable = [i for i in sorted(st.known) if all(has_resource(S, si, r) for r in S.items[i]["needs"])]
        if len(usable) < 2:
            continue
        aff = np.array([S.items[i]["aff"] for i in usable])
        p_lever = need / need.sum()
        tiers = np.array([S.items[i]["tier"] for i in usable])
        cand_rows = np.flatnonzero(mine)
        cw = (qual * funded)[cand_rows]
        cw = cw / cw.sum()
        for _ in range(min(attempts, 30)):
            lever = rng.choice(len(LEVERS), p=p_lever)      # the problem this inventor works on
            wa = aff[:, lever] + 0.03
            wa = wa / wa.sum()
            ja = rng.choice(len(usable), p=wa)
            ia = usable[ja]
            close = np.flatnonzero(np.abs(tiers - tiers[ja]) <= 2)
            wb = wa[close] / wa[close].sum()
            ib = usable[int(close[rng.choice(len(close), p=wb)])]
            if ia == ib or S.items[ia]["noun"] == S.items[ib]["noun"]:
                continue
            a, b = min(ia, ib), max(ia, ib)
            syn = _hash01(P["seed"], "pair", a, b)
            if syn < 0.5:
                continue
            item = S.pair_item.get((a, b))
            if item is not None and item in st.known:
                continue
            inventor = int(rng.choice(cand_rows, p=cw))
            if rng.random() > 0.35 * float(np.clip(qual[inventor], 0.3, 2.5)) * syn:
                continue
            invent(S, si, a, b, syn, inventor)
    diffuse(S)
    for st in S.states:
        if st.alive:
            recompute_levers(S, st)
    rails(S)


def invent(S, si, a, b, syn, inventor):
    pp = S.pp
    st = S.states[si]
    item = S.pair_item.get((a, b))
    if item is None:
        A, B = S.items[a], S.items[b]
        v = (A["aff"] + B["aff"]) ** 1.25     # what both parts are good at dominates: lineages specialise
        v = v / max(np.linalg.norm(v), 1e-9)
        tier = max(A["tier"], B["tier"]) + 1
        mag = (0.01 + 0.0045 * min(A["tier"] + B["tier"], 10)) * (0.6 + syn)
        effect = np.where(v > 0.2, v * mag, 0.0)
        lead = LEVERS[int(np.argmax(v))]
        h1, h2 = _hash01(S.P["seed"], "adj", a, b), _hash01(S.P["seed"], "noun", a, b)
        noun = DEVICE[lead][int(h2 * len(DEVICE[lead]))] if tier >= 2 else (B if h2 < 0.5 else A)["noun"]
        adjs = [x for x in ADJ[lead] if x[:5] != noun[:5] and noun[:5] not in x] or ADJ[lead]
        adj = adjs[int(h1 * len(adjs))]
        taken = {x["name"] for x in S.items}
        name = f"{adj} {noun}"
        for other in (A["noun"], B["noun"]):
            if name not in taken:
                break
            if other != noun and other not in adj:
                name = f"{adj} {other} {noun}"
        k = 1
        base = name
        roman = ["", "", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
        while name in taken:
            k += 1
            name = f"{base} {roman[k] if k < len(roman) else k}"
        S.items.append(dict(name=name, noun=noun, tier=tier, aff=v, needs=A["needs"] | B["needs"], base=False))
        item = len(S.items) - 1
        S.pair_item[(a, b)] = item
        inv = dict(item=item, name=name, parts=(A["name"], B["name"]), tier=tier, effect=effect, lead=lead,
                   first_state=si, first_year=S.year, inventor=int(pp.pid[inventor]), found=[(si, S.year)])
        S.inventions.append(inv)
        S.remember(int(pp.pid[inventor]))
        pp.rep[inventor] += 1.5 + tier * 0.3
        if True:                      # every invention is recorded; the chronicle picks the great ones
            S.log.note("invention", f"{S.name(int(pp.pid[inventor]))} of {st.name} combines {_the(A)} and "
                       f"{_the(B)} into the {name}.", state=si, item=item, tier=tier, lever=lead)
    else:
        inv = next(x for x in S.inventions if x["item"] == item)
        inv["found"].append((si, S.year))
        S.multiple_discoveries.append((item, si, S.year, inv["first_state"], inv["first_year"]))
        if S.year - inv["first_year"] < 40:
            S.log.note("independent", f"{st.name} arrives at the {inv['name']} on its own, "
                       f"{S.year - inv['first_year']} years after {S.states[inv['first_state']].name}.",
                       state=si, item=item)
    st.known.add(item)


def diffuse(S):
    """Ideas cross borders with trade, migrants and spies."""
    rng, P = S.rng, S.P
    alive = [i for i, s in enumerate(S.states) if s.alive]
    trade = S.trade_by_state
    for i in alive:
        A = S.states[i]
        for j in alive:
            if i == j:
                continue
            B = S.states[j]
            new = A.known - B.known
            if not new:
                continue
            link = 1.0
            if i < trade.shape[0] and j < trade.shape[1]:
                link += 4 * trade[j, i] + 4 * trade[i, j]
            p = P["diffusion"] * link
            for item in new:
                if rng.random() < p:
                    B.known.add(item)


def recompute_levers(S, st):
    """Effects add up with diminishing returns toward a ceiling for each lever."""
    tot = np.zeros(len(LEVERS))
    for inv in S.inventions:
        if inv["item"] in st.known:
            tot += inv["effect"]
    caps = np.array([CAPS[k] for k in LEVERS])
    lev = 1 + (caps - 1) * (1 - np.exp(-tot * 1.2 / (caps - 1)))
    st.levers = {k: float(lev[i]) for i, k in enumerate(LEVERS)}


def rails(S):
    """Realms with advanced land transport build roads, then railways; shipping improves with
    water transport. Transport costs are rebuilt when things change."""
    w = S.world
    changed = False
    for p in range(w.n_prov):
        o = S.prov_owner[p]
        lt = S.lever_arr("transport_land")[o]
        road = min(1.0, max(0.0, (lt - 1.0) / 1.2))
        rail = bool(lt >= 2.3)
        if abs(road - w.road[p]) > 0.1 or rail != bool(w.rail[p]):
            w.road[p] = road
            w.rail[p] = rail
            changed = True
    wl = float(np.median(S.lever_arr("transport_water")[:-1])) if len(S.states) else 1.0
    if abs(wl - w.water_lever) > 0.1:
        w.water_lever = wl
        changed = True
    # better carts, wagons and coaching roads everywhere, on top of each realm's own roads and rails
    ll = float(np.sqrt(np.median(S.lever_arr("transport_land")[:-1]))) if len(S.states) else 1.0
    if abs(ll - w.land_lever) > 0.05:
        w.land_lever = ll
        changed = True
    changed = changed or getattr(S, "transport_dirty", False)
    if changed and S.year - getattr(S, "transport_year", 0) >= 3:
        w.update_transport()
        S.transport_year = S.year
        S.transport_dirty = False
