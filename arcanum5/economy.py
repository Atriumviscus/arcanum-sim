"""Markets, production, trade and consumption.

Each province has one market run by a "dealer" (the local merchants as a group). Sellers sell
to the dealer at the bid price, buyers buy at the ask price. Prices rise when the dealer's
stock runs short relative to demand and fall when it piles up. Money moves between people,
dealers, firms, states and churches; nothing is created except by minting gold.

Food is harvested once a year and must last until the next harvest, so prices climb before the
harvest and fall after it. A household that can't afford food goes hungry even when the market
has grain: famine can happen with food present, as Amartya Sen showed for Bengal in 1943."""

import numpy as np

from .config import GD, GOODS, OCC, SK

SPREAD = 0.06
FOOD, FUEL, IRON, GOOD = GD["food"], GD["fuel"], GD["iron"], GD["goods"]
COVER_CAP = np.array([7.0, 6.0, 6.0, 6.0])      # seasons of demand a dealer is willing to hold
FUEL_SEASON = np.array([1.0, 0.3, 0.7, 2.0])     # spring, summer, autumn, winter


# ---------------------------------------------------------------- money in and out
def credit_income(S, idx, amount, tax=True, tithe=True):
    """Pay people: taxes, corruption and tithes are taken out on the way."""
    if len(idx) == 0:
        return
    pp, P = S.pp, S.P
    amount = np.asarray(amount, float)
    prov = pp.prov[idx].astype(np.int64)
    st = S.prov_owner[prov]
    taxv = np.zeros(len(idx))
    if tax:
        rate = S.tax_rate_arr[st] * S.compliance[prov]
        taxv = amount * rate
    tith = amount * P["tithe"] * pp.piety[idx] if tithe else np.zeros(len(idx))
    net = amount - taxv - tith
    np.add.at(pp.wealth, idx, net)
    np.add.at(pp.income, idx, amount)
    skim = taxv * S.corrupt[prov]
    S.skim_by_prov += np.bincount(prov, skim, minlength=S.world.n_prov)
    ok = st >= 0
    S.tax_by_state += np.bincount(st[ok], (taxv - skim)[ok], minlength=len(S.tax_by_state))
    S.tithe_by_rel += np.bincount(pp.religion[idx], tith, minlength=len(S.tithe_by_rel))


def sell_to_market(S, prov, g, qty, ret_qty=False, count=True):
    """Sellers hand goods to the province dealer at the bid price. A dealer only buys what it can
    hope to sell (a few seasons of local and export demand) and only what its purse and credit
    allow; the rest finds no buyer. So a glut hits the seller, not the merchant, and no money is
    created out of thin air. Returns what each seller is paid (and how much was taken)."""
    prov = np.asarray(prov, np.int64)
    qty = np.maximum(np.asarray(qty, float), 0)
    n = S.world.n_prov
    offered = np.bincount(prov, qty, minlength=n)
    want = COVER_CAP[g] * (S.dem_ema[:, g] + S.export_ema[:, g]) + 8.0
    room = np.maximum(0.0, want - S.stock[:, g])
    ratio = np.minimum(1.0, room / np.maximum(offered, 1e-12))
    # price impact: a big lot (a harvest, a flood of ore) is bought at a price between today's and
    # the one the market will settle at once the lot is in stock
    after = target_price(S, g, S.stock[:, g] + offered * ratio)
    bid = np.minimum(S.price[:, g], 0.5 * (S.price[:, g] + after)) * (1 - SPREAD / 2)
    afford = np.maximum(0.0, S.M + 0.6 * S.TPY * S.turn_ema + 20.0)     # a year's credit against turnover
    value = offered * ratio * bid
    ratio = ratio * np.minimum(1.0, afford / np.maximum(value, 1e-12))
    acc = qty * ratio[prov]
    pay = acc * bid[prov]
    took = np.bincount(prov, acc, minlength=n)
    S.stock[:, g] += took
    S.M -= np.bincount(prov, pay, minlength=n)
    S.supply_tick[:, g] += took
    if count:
        S.unsold_year[g] += float((offered - took).sum())
        S.offered_year[g] += float(offered.sum())
    return (pay, acc) if ret_qty else pay


def cover_target(S):
    """Seasons of demand a market wants in stock: grain must last until the next harvest."""
    to_harvest = (S.P["harvest_tick"] - S.season) % S.TPY
    to_harvest = S.TPY if to_harvest == 0 else to_harvest
    return np.array([to_harvest + 0.5, 2.0, 2.0, 2.0])


def target_price(S, g, stock):
    P = S.P
    cover = stock / np.maximum(S.dem_ema[:, g], 1e-6)
    gname = GOODS[g]
    base = P["base_price"][gname]
    pt = base * np.power(np.maximum(cover / cover_target(S)[g], 0.02), -P["price_elasticity"][gname])
    return np.clip(pt, base * 0.12, base * 9)


def buy_from_market(S, prov, g, qty):
    """Buy up to qty (already checked against stock). Returns the cost."""
    prov = np.asarray(prov, np.int64)
    qty = np.maximum(np.asarray(qty, float), 0)
    cost = qty * S.price[prov, g] * (1 + SPREAD / 2)
    np.add.at(S.stock[:, g], prov, -qty)
    np.add.at(S.M, prov, cost)
    np.add.at(S.sales_tick, prov, cost)
    return cost


def invest_spend(S, prov, amount):
    """Money spent building or equipping works is not lost: it buys tools, timber and iron from
    the local dealers and pays the builders. Investment is demand (and a building boom is a boom)."""
    if amount <= 0:
        return
    pp = S.pp
    prov = int(prov)
    done = 0.0
    for g, share in ((GOOD, 0.3), (IRON, 0.2)):
        ask = S.price[prov, g] * (1 + SPREAD / 2)
        q = min(S.stock[prov, g] * 0.8, amount * share / max(ask, 1e-9))
        S.dem_now[prov, g] += amount * share / max(ask, 1e-9)
        if q > 0:
            done += float(buy_from_market(S, [prov], g, [q])[0])
    rest = amount - done
    work = np.flatnonzero(pp.alive & (pp.prov == prov) & (S.age >= 16)
                          & np.isin(pp.occ, [OCC["laborer"], OCC["idle"], OCC["craftsman"]]))
    if len(work) == 0:
        work = np.flatnonzero(pp.alive & (pp.prov == prov) & (S.age >= 16))
    if len(work):
        credit_income(S, work, np.full(len(work), rest / len(work)))
    else:
        S.M[prov] += rest
    S.invest_year = getattr(S, "invest_year", 0.0) + amount


# ---------------------------------------------------------------- tick
def tick(S):
    S.tax_by_state[:] = 0
    S.skim_by_prov[:] = 0
    S.tithe_by_rel[:] = 0
    S.supply_tick[:] = 0
    S.dem_now[:] = 0
    firms_tick(S)
    crafts_tick(S)
    pay_wages(S)
    if S.season == S.P["harvest_tick"]:
        harvest(S)
    trade(S)
    barn_sales(S)
    consume(S)
    update_prices(S)
    settle_public_money(S)


def employees_by_org(S):
    pp = S.pp
    emp = pp.alive & (pp.employer >= 0)
    counts = np.bincount(pp.employer[emp], minlength=len(S.orgs))
    tech = emp & (pp.occ == OCC["technologist"])
    techs = np.bincount(pp.employer[tech], minlength=len(S.orgs))
    return counts, techs


def firms_tick(S):
    P, TPY, w = S.P, S.TPY, S.world
    counts, techs = employees_by_org(S)
    S.emp_counts = counts
    for f in S.firms:
        if not f.alive:
            continue
        workers = counts[f.id] - techs[f.id]
        if workers <= 0:
            f.output_last = 0.0
            continue
        lev = S.levers_of_prov(f.prov)
        eng = 1.0 + 0.15 * min(techs[f.id], 2)
        revenue = cost = 0.0
        if f.sector in ("iron", "coal", "gold"):
            d = f.deposit
            rem = w.dep_amount[d] / w.dep_init[d]
            out = workers * P["mine_output"][f.sector] / TPY * lev["mine"] * eng * rem ** 0.4
            out = min(out / w.dep_diff[d] * f.condition, w.dep_amount[d])
            w.dep_amount[d] -= out
            if f.sector == "gold":
                revenue = out * P["gold_value"]
                S.gold_minted += revenue
            else:
                g = FUEL if f.sector == "coal" else IRON
                pay, acc = sell_to_market(S, [f.prov], g, [out], ret_qty=True)
                revenue = float(pay[0])
                w.dep_amount[d] += out - float(acc[0])     # what nobody would buy stays in the ground
                out = float(acc[0])
        else:
            prod = P["workshop_output"] / TPY * lev["industry"] * eng * f.condition
            want = workers * prod
            iron_need, fuel_need = 0.03 * (1 + 0.5 * f.mechanization), 0.1 * (1 + 0.5 * f.mechanization)
            S.dem_now[f.prov, IRON] += want * iron_need
            S.dem_now[f.prov, FUEL] += want * fuel_need
            avail = min(S.stock[f.prov, IRON] / iron_need, S.stock[f.prov, FUEL] / fuel_need) * 0.5
            out = max(0.0, min(want, avail))
            S.work_want[f.prov] += want
            if out > 0:
                # produce to order: only what the dealer takes, and buy the inputs for that
                pay, acc = sell_to_market(S, [f.prov], GOOD, [out], ret_qty=True)
                out = float(acc[0])
                revenue = float(pay[0])
                cost = float(buy_from_market(S, [f.prov], IRON, [out * iron_need])[0])
                cost += float(buy_from_market(S, [f.prov], FUEL, [out * fuel_need])[0])
            S.work_made[f.prov] += out
        f.output_last = out
        if f.sector == "workshop":
            S.goods_out_year += out
        f.cash += revenue - cost
        f.rev_year = getattr(f, "rev_year", 0.0) + revenue - cost


def crafts_tick(S):
    """Self-employed craftsmen turn fuel into goods."""
    pp, P, TPY = S.pp, S.P, S.TPY
    cr = np.flatnonzero(pp.alive & (pp.occ == OCC["craftsman"]))
    if len(cr) == 0:
        return
    prov = pp.prov[cr].astype(np.int64)
    craft_lev = S.lever_arr("industry")[S.prov_owner[prov]] ** 0.35
    out = P["craft_output"] / TPY * (0.6 + 0.4 * pp.skill[cr, SK["craft"]]) * craft_lev
    fuel = out * 0.12
    n_prov = S.world.n_prov
    need = np.bincount(prov, fuel, minlength=n_prov)
    S.dem_now[:, FUEL] += need
    ok = np.minimum(1.0, S.stock[:, FUEL] / np.maximum(need, 1e-9))
    out *= ok[prov]
    fuel *= ok[prov]
    pay, acc = sell_to_market(S, prov, GOOD, out, ret_qty=True)
    fuel = fuel * acc / np.maximum(out, 1e-12)
    out = acc
    cost = buy_from_market(S, prov, FUEL, fuel)
    S.goods_out_year += float(out.sum())
    credit_income(S, cr, np.maximum(pay - cost, 0))


def harvest(S):
    """The year's crops and firewood come in. Dues are paid in grain first (rent to the landlord,
    taxes to the state, tithes to the church); the household keeps a year's food and firewood;
    only the surplus is sold. A failed harvest therefore hits the farm family's own table."""
    pp, P, w = S.pp, S.P, S.world
    far = np.flatnonzero(pp.alive & (pp.occ == OCC["farmer"]) & (S.age >= 14))
    if len(far) == 0:
        return
    cell = pp.x[far].astype(np.int64) * w.H + pp.y[far]
    ncell = w.W * w.H
    weight = 0.7 + 0.3 * np.clip(pp.skill[far, SK["farm"]], 0, 2)
    L = np.bincount(cell, weight, minlength=ncell)
    prov_c = np.clip(w.prov_map.ravel(), 0, None)
    owner = S.prov_owner[prov_c]
    farm_lev = S.lever_arr("farm")[owner]
    Y = S.farm_A * w.fertility.ravel() * S.irrigation[prov_c] * S.weather[prov_c] * farm_lev
    Y = Y * np.power(np.maximum(L, 1e-9), P["farm_exponent"])
    Y[L <= 0] = 0
    food = Y[cell] * weight / np.maximum(L[cell], 1e-9)
    wood_cell = w.wood.ravel()
    # firewood is winter work: the dearer it is, the more of it country people cut and cart to
    # market (until the woods give out)
    dear = S.price[pp.prov[far], FUEL] / (P["base_price"]["fuel"] * S.cpi)
    wood = S.wood_rate * wood_cell[cell] * np.clip(dear, 0.5, 3.0) ** 0.8

    prov = pp.prov[far].astype(np.int64)
    # harvest hands: the reaping is done by everyone who can hold a sickle, and they are paid in
    # grain (with gleaning, the largest part of a rural labourer's year)
    hands_share = P["harvest_wage"]
    wages_in_kind = food * hands_share
    food = food - wages_in_kind
    hw_p = np.bincount(prov, wages_in_kind, minlength=w.n_prov)
    poor = np.flatnonzero(pp.alive & (S.age >= 14) & (S.age < 60)
                          & np.isin(pp.occ, [OCC["idle"], OCC["laborer"], OCC["craftsman"], OCC["farmer"]]))
    hh0 = S.hh if S.hh is not None and len(S.hh) == pp.n else economy_household(S)
    need0 = np.bincount(hh0, np.where(S.age >= 16, 1.0, 0.6) * pp.alive, minlength=pp.n)
    short0 = np.maximum(0, need0 - pp.store)
    poor = poor[short0[hh0[poor]] > 0]
    if len(poor):
        pprov = pp.prov[poor].astype(np.int64)
        cnt = np.bincount(pprov, minlength=w.n_prov)
        np.add.at(pp.store, hh0[poor], hw_p[pprov] / np.maximum(cnt[pprov], 1))
        left = hw_p * (cnt == 0)
    else:
        left = hw_p
    food = food + left[prov] * 0 + wages_in_kind * (left[prov] > 0)
    st = S.prov_owner[prov]
    serf = S.serf_arr[st]
    land = S.landpol_arr[st]
    rent_r = np.where(serf, P["serf_rent_rate"], P["rent_rate"])
    rent_r = np.where(land == 3, 0.0, rent_r) * S.rent_share[prov]      # free villages owe no rent
    tax_r = S.tax_rate_arr[st] * S.compliance[prov]
    tithe_r = P["tithe"] * pp.piety[far]
    after = food * (1 - rent_r - tax_r - tithe_r)

    # the household keeps what it needs for the year
    hh = S.hh if S.hh is not None and len(S.hh) == pp.n else economy_household(S)
    head = hh[far]
    adult = S.age >= 16
    need_year = np.bincount(hh, np.where(adult, 1.0, 0.6) * pp.alive, minlength=pp.n)
    hh_after = np.bincount(head, after, minlength=pp.n)
    room = np.maximum(0, need_year * 1.05 - pp.store)
    hh_keep = np.minimum(hh_after, room)
    keep = after * hh_keep[head] / np.maximum(hh_after[head], 1e-9)
    np.add.at(pp.store, head, keep)
    fneed = np.bincount(hh, 0.25 * pp.alive, minlength=pp.n)
    hh_wood = np.bincount(head, wood, minlength=pp.n)
    froom = np.maximum(0, fneed - pp.fstore)
    hh_fkeep = np.minimum(hh_wood, froom)
    fkeep = wood * hh_fkeep[head] / np.maximum(hh_wood[head], 1e-9)
    np.add.at(pp.fstore, head, fkeep)

    sold = after - keep
    dues = food - after
    pay_food, took = sell_to_market(S, prov, FOOD, sold + dues, ret_qty=True)
    pay_wood, wtook = sell_to_market(S, prov, FUEL, wood - fkeep, ret_qty=True)
    # grain nobody will buy stays in the barn (where it slowly rots): in a glut the landlord takes
    # his rent in coin at the going rate, and what he can't sell he remits; trees nobody needs stay standing
    np.add.at(pp.store, head, (sold + dues) * (1 - took / np.maximum(sold + dues, 1e-12)))
    take = np.bincount(cell, fkeep + wtook, minlength=ncell)
    w.wood = np.clip(wood_cell - take * 0.002, 0, None).reshape(w.W, w.H)
    unit = pay_food / np.maximum(sold + dues, 1e-12)
    credit_income(S, far, sold * unit + pay_wood, tax=False, tithe=False)
    # the grain a family keeps to eat is income too, though no coin changes hands
    np.add.at(pp.income, far, keep * S.price[prov, FOOD] * (1 - SPREAD / 2))
    rent = food * rent_r * unit
    taxv = food * tax_r * unit
    skim = taxv * S.corrupt[prov]
    S.skim_by_prov += np.bincount(prov, skim, minlength=w.n_prov)
    ok = st >= 0
    S.tax_by_state += np.bincount(st[ok], (taxv - skim)[ok], minlength=len(S.tax_by_state))
    S.tithe_by_rel += np.bincount(pp.religion[far], food * tithe_r * unit, minlength=len(S.tithe_by_rel))
    S.harvest_food += np.bincount(prov, food, minlength=w.n_prov)
    distribute_rent(S, np.bincount(prov, rent, minlength=w.n_prov))


def economy_household(S):
    S.hh = household(S)
    return S.hh


def distribute_rent(S, rent_by_prov):
    """Rent follows the manor. Church manors pay the church, crown manors the treasury, a noble
    manor its lord: less the count's due, less what the crown can make him pay, less what he sets
    aside to keep his retainers. Free villages pay no one (they never owed it)."""
    pp, P = S.pp, S.P
    mp, ms, mk = S.manor_prov, S.manor_share, S.manor_kind
    if len(mp) == 0:
        return
    share = np.maximum(S.rent_share, 1e-9)
    due = rent_by_prov[mp] * ms / share[mp] * (mk != 3)
    st_of = S.prov_owner[mp]
    rows = pp.idx(S.manor_holder)
    count_rows = pp.idx(S.title_holder)
    pay_idx, pay_amt = [], []
    for m in np.flatnonzero(due > 0):
        g = float(due[m])
        p, st, kind = int(mp[m]), int(st_of[m]), int(mk[m])
        state = S.states[st] if st >= 0 else None
        if kind == 1:
            ch = S.churches[int(S.manor_church[m])]
            ch.cash += g
            ch.revenue_year = getattr(ch, "revenue_year", 0.0) + g
            continue
        if kind == 2:
            if state is not None and state.alive:
                S.tax_by_state[st] += g
            else:
                S.M[p] += g
            continue
        r = int(rows[m])
        lords = bool(S.lords_arr[st])
        house = S.house_by_hid.get(int(pp.house[r])) if r >= 0 else None
        if r < 0:                       # between lords: the steward banks it for the heir
            S.M[p] += g
            continue
        rest = g
        if st >= 0 and state.alive:
            if lords:
                auth = state.authority
                c = int(count_rows[p])
                if c >= 0 and c != r:
                    cut = P["count_cut"] * g * (1 - auth)
                    pay_idx.append(c)
                    pay_amt.append(cut)
                    rest -= cut
                tax = g * state.tax_rate * auth          # lords pay what the crown can make them pay
            else:
                tax = g * state.tax_rate * float(S.compliance[p])
            S.tax_by_state[st] += tax
            rest -= tax
        if house is not None and house.alive and lords:
            levy = P["retinue_share"] * rest
            house.cash += levy
            house.levy_year += levy
            rest -= levy
        pay_idx.append(r)
        pay_amt.append(rest)
    if pay_idx:
        credit_income(S, np.array(pay_idx, np.int64), np.array(pay_amt), tax=False, tithe=False)


# ---------------------------------------------------------------- trade
def trade(S):
    """Merchants buy where goods are cheap and sell where they're dear, if the gap beats the
    cost of shipping. Bandits on the road take a cut."""
    P, w = S.P, S.world
    n = w.n_prov
    pp = S.pp
    mer = pp.alive & (pp.occ == OCC["merchant"])
    # what can be moved out of a province each season: the merchants' capital and skill, plus the
    # carters and bargemen any populated place has
    adults = np.bincount(pp.prov[pp.alive & (S.age >= 16)], minlength=n)
    # (a merchant turns over his own capital, and what his name will borrow, about once a season)
    cap = np.bincount(pp.prov[mer], (0.5 + pp.skill[mer, SK["commerce"]]) * 4.0 * S.cpi
                      + 0.8 * np.maximum(pp.wealth[mer], 0), minlength=n) + 0.5 + 0.08 * adults * S.cpi
    # a railway or a steamer carries what a thousand carts could not
    own = S.prov_owner
    cap = cap * np.maximum(S.lever_arr("transport_land")[own], S.lever_arr("transport_water")[own])
    S.carry_cap = cap
    risk = S.bandit_risk
    loss = 1 - (1 - risk[:, None]) * (1 - risk[None, :])
    np.fill_diagonal(loss, 0)
    banned = S.export_ban                                   # provinces whose state bans food exports
    merchant_gain = np.zeros(n)
    carrier_pay = np.zeros(n)
    loot = np.zeros(n)
    shipped = np.zeros((n, len(GD)))
    for gname, g in GD.items():
        p = S.price[:, g]
        tc = w.T * P["transport_cost"][gname] * S.border_cost
        gap = p[None, :] * (1 - loss) * (1 - SPREAD / 2) - p[:, None] * (1 + SPREAD / 2) - tc
        gap[gap <= 0] = 0
        if gname == "food":
            gap[banned, :] = 0
        # what could be sold abroad at a profit: dealers stock up for it next season
        pot = ((gap > 0) * S.dem_ema[None, :, g]).sum(1) * 0.5
        S.export_pot[:, g] = 0.7 * S.export_pot[:, g] + 0.3 * pot
        if not gap.any():
            continue
        exportable = np.maximum(0, S.stock[:, g] - S.dem_ema[:, g] * 1.5)
        F = P["trade_intensity"] * (gap / p[None, :]) * exportable[:, None]
        F = np.minimum(F, S.dem_ema[None, :, g] * 2.0)
        # cargoes keep coming while the price gap lasts (at most two seasons of the destination's
        # demand at a time); arrivals push its price down until the gap closes
        out = F.sum(1)
        scale = np.minimum(1.0, 0.6 * exportable / np.maximum(out, 1e-9))
        value = (F.sum(1) * scale) * p
        scale = scale * np.minimum(1.0, cap / np.maximum(value, 1e-9))
        F = F * scale[:, None]
        if F.sum() < 1e-9:
            continue
        # a merchant knows a big cargo will sink the price where it lands: he sends less, until
        # what he expects to be paid on arrival covers what he paid at home and the carriage
        for _ in range(4):
            arrive = F * (1 - loss)
            after = target_price(S, g, S.stock[:, g] - F.sum(1) + arrive.sum(0))
            p_in = np.minimum(p, 0.5 * (p + after)) * (1 - SPREAD / 2)
            exp_gain = (arrive * p_in[None, :]).sum(1) - F.sum(1) * p * (1 + SPREAD / 2) - (F * tc).sum(1)
            bad = exp_gain < 0
            if not bad.any():
                break
            F[bad] *= 0.4
        else:
            F[bad] = 0.0
        if F.sum() < 1e-9:
            continue
        arrive = F * (1 - loss)
        if gname == "food":
            S.food_export_year += F.sum(1) - arrive.sum(0)
        S.stock[:, g] -= F.sum(1)
        S.stock[:, g] += arrive.sum(0)
        shipped[:, g] = F.sum(1)
        # merchants sell on arrival at the price the destination settles at once the cargo is in:
        # they, not the local dealers, carry the risk of a falling market
        after = target_price(S, g, S.stock[:, g])
        p_in = np.minimum(p, 0.5 * (p + after)) * (1 - SPREAD / 2)
        buy = F.sum(1) * p * (1 + SPREAD / 2)
        sellv = arrive.sum(0) * p_in
        S.M += buy
        S.M -= sellv
        transport = (F * tc).sum(1)
        merchant_gain += (arrive * p_in[None, :]).sum(1) - buy - transport
        carrier_pay += transport
        lost_val = (F - arrive) * p[None, :]
        loot += 0.5 * (lost_val.sum(1) + lost_val.sum(0))
        S.trade_flow[:, :] += F * p[:, None]
    S.export_ema = 0.7 * S.export_ema + 0.3 * shipped
    # merchants of the exporting province earn the margin; carters and boatmen the freight
    mi = np.flatnonzero(mer)
    cnt = np.bincount(pp.prov[mi], minlength=n) if len(mi) else np.zeros(n, int)
    if len(mi):
        g_each = merchant_gain[pp.prov[mi]] / np.maximum(cnt[pp.prov[mi]], 1)
        credit_income(S, mi, np.maximum(g_each, 0))
        np.add.at(pp.wealth, mi, np.minimum(g_each, 0))          # a lost cargo comes out of the purse
        np.add.at(pp.income, mi, np.minimum(g_each, 0))
    # where no merchant lives, the carriers who took the cargo out keep the margin (or the loss)
    carrier_pay += np.where(cnt == 0, merchant_gain, 0.0)
    lab = np.flatnonzero(pp.alive & np.isin(pp.occ, [OCC["laborer"], OCC["idle"], OCC["farmer"]]) & (S.age >= 16))
    if len(lab):
        cnt = np.bincount(pp.prov[lab], minlength=n)
        each = carrier_pay[pp.prov[lab]] / np.maximum(cnt[pp.prov[lab]], 1)
        credit_income(S, lab, np.maximum(each, 0))
        np.add.at(pp.wealth, lab, np.minimum(each, 0))
        leftover = carrier_pay * (cnt == 0)
        S.M += leftover
    S.loot_by_prov += loot


# ---------------------------------------------------------------- households
def household(S):
    """Row index of each person's household head (married women head their household).
    Children, and unmarried sons and daughters who still live in the same province, belong to
    their parents' household; widowed old people move in with one of their children (the stem
    family). Pooling food and money this way is how most people survived a bad year."""
    pp = S.pp
    n = pp.n
    hh = np.arange(n)
    age = S.age
    adult = age >= 16
    sp, mo, fa = S.kin_spouse, S.kin_mother, S.kin_father
    alive = pp.alive
    sp_ok = (sp >= 0) & alive[np.maximum(sp, 0)]
    mm = adult & ~pp.female & sp_ok
    hh[mm] = sp[mm]
    mo_ok = (mo >= 0) & alive[np.maximum(mo, 0)]
    fa_ok = (fa >= 0) & alive[np.maximum(fa, 0)]
    same_mo = mo_ok & (pp.prov[np.maximum(mo, 0)] == pp.prov)
    same_fa = fa_ok & (pp.prov[np.maximum(fa, 0)] == pp.prov)
    # old people without a spouse join a married child's household in the same province
    old = alive & (age >= 60) & ~sp_ok
    married_kid = alive & adult & sp_ok
    host = np.full(n, -1)
    kid_m = married_kid & mo_ok
    host[mo[kid_m]] = hh[np.flatnonzero(kid_m)]
    kid_f = married_kid & fa_ok
    host[fa[kid_f]] = hh[np.flatnonzero(kid_f)]
    moved = old & (host >= 0)
    moved &= pp.prov[np.maximum(host, 0)] == pp.prov
    hh[moved] = host[moved]
    # children and unmarried adult children live with their parents
    stay = alive & ~sp_ok & ~moved & (~adult | (age < 35))
    parent_hh = np.where(same_mo | ~adult & mo_ok, hh[np.maximum(mo, 0)],
                         np.where(same_fa | ~adult & fa_ok, hh[np.maximum(fa, 0)], -1))
    ok = stay & (parent_hh >= 0)
    hh[ok] = parent_hh[ok]
    # a head that itself moved: follow one more step so everyone points at a real head
    hh = hh[hh]
    return hh


def barn_sales(S):
    """Households holding more grain than they need until the next harvest sell some of it,
    more eagerly when prices are high (the 'hoarders' of the bread riots)."""
    pp, P, TPY = S.pp, S.P, S.TPY
    hh = household(S)
    S.hh = hh
    adult = pp.alive & (S.age >= 16)
    need = np.bincount(hh, np.where(adult, 1.0, 0.6) * pp.alive / TPY, minlength=pp.n)
    to_h = (P["harvest_tick"] - S.season) % TPY
    to_h = TPY if to_h == 0 else to_h
    excess = pp.store - need * (to_h + 1) * 1.1
    hs = np.flatnonzero((excess > 0.05) & (need > 0))
    if len(hs) == 0:
        return
    ps = pp.prov[hs].astype(np.int64)
    rel = S.price[ps, FOOD] / np.maximum(S.price_ref[ps], 1e-6)
    offer = excess[hs] * np.clip(0.25 * rel, 0.1, 0.8)
    pay, took = sell_to_market(S, ps, FOOD, offer, ret_qty=True, count=False)
    pp.store[hs] -= took
    credit_income(S, hs, pay, tax=False, tithe=False)


def consume(S):
    pp, P, TPY = S.pp, S.P, S.TPY
    n = pp.n
    n_prov = S.world.n_prov
    alive = pp.alive
    adult = alive & (S.age >= 16)
    hh = household(S)
    S.hh = hh
    need = np.where(adult, 1.0, 0.6) * alive / TPY
    w_before = np.where(adult, np.maximum(pp.wealth, 0), 0)        # purses as they were when shopping began
    B = np.bincount(hh, w_before, minlength=n)
    N = np.bincount(hh, need, minlength=n)
    heads = np.flatnonzero(N > 0)
    ph = pp.prov[heads].astype(np.int64)
    ask = S.price * (1 + SPREAD / 2)
    budget = B[heads].copy()
    Nh = N[heads]

    # poor relief from churches before shopping
    budget += relief(S, heads, ph, budget, Nh * ask[ph, FOOD])

    # food first: from the household's own store, then the market
    cost1 = Nh * ask[ph, FOOD]
    comfort = np.clip(budget / np.maximum(cost1 * TPY * 3, 1e-9) - 1, 0, 1)
    want = Nh * (1 + 0.25 * comfort)
    own = np.minimum(pp.store[heads], want)
    pp.store[heads] -= own
    pp.store *= 1 - P["spoilage"] / TPY
    rest = want - own
    afford = np.minimum(1.0, budget / np.maximum(rest * ask[ph, FOOD], 1e-9))
    q = rest * afford
    D = np.bincount(ph, q, minlength=n_prov)
    ration = np.minimum(1.0, S.stock[:, FOOD] / np.maximum(D, 1e-9))
    q *= ration[ph]
    spend = buy_from_market(S, ph, FOOD, q)
    S.dem_now[:, FOOD] += np.bincount(ph, rest, minlength=n_prov)
    nutr_h = (q + own) / np.maximum(Nh, 1e-9)
    left = budget - spend

    # fuel (more in winter)
    fneed_all = Nh * 0.25 * FUEL_SEASON[S.season]
    fown = np.minimum(pp.fstore[heads], fneed_all)
    pp.fstore[heads] -= fown
    fneed = fneed_all - fown
    fa = np.minimum(1.0, left / np.maximum(fneed * ask[ph, FUEL], 1e-9))
    fq = fneed * fa
    D = np.bincount(ph, fq, minlength=n_prov)
    ration = np.minimum(1.0, S.stock[:, FUEL] / np.maximum(D, 1e-9))
    fq *= ration[ph]
    fspend = buy_from_market(S, ph, FUEL, fq)
    S.dem_now[:, FUEL] += np.bincount(ph, fneed, minlength=n_prov)
    warm_h = (fq + fown) / np.maximum(fneed_all, 1e-9)
    left -= fspend

    # goods: clothes, pots and tools are bought as a need once food and fuel are covered; finer
    # things with what's spare beyond half a year's food
    reserve = cost1 * TPY
    basic = np.minimum(Nh * P["goods_need"], np.maximum(0, left) * 0.5 / ask[ph, GOOD])
    gwant = basic + (P["goods_propensity"] / TPY * np.maximum(0, left - 0.5 * reserve)) / ask[ph, GOOD]
    D = np.bincount(ph, gwant, minlength=n_prov)
    ration = np.minimum(1.0, S.stock[:, GOOD] / np.maximum(D, 1e-9))
    gq = gwant * ration[ph]
    gspend = buy_from_market(S, ph, GOOD, gq)
    S.dem_now[:, GOOD] += D
    left -= gspend
    # services: maids, cooks, shop assistants, barbers, cab drivers. The better-off spend part of
    # what's spare on them (in 1900 domestic service was Britain's largest job for women)
    serv = np.flatnonzero(pp.alive & (pp.occ == OCC["servant"]))
    sspend = np.zeros(len(heads))
    if len(serv):
        scount = np.bincount(pp.prov[serv], minlength=n_prov)
        sspend = P["service_propensity"] / TPY * np.maximum(0, left - reserve) * (scount[ph] > 0)
        pool = np.bincount(ph, sspend, minlength=n_prov)
        credit_income(S, serv, pool[pp.prov[serv]] / np.maximum(scount[pp.prov[serv]], 1))
    total = spend + fspend + gspend + sspend

    # take the spending out of the adults' purses, in proportion to what each holds
    spend_full = np.zeros(n)
    spend_full[heads] = total
    budget_full = np.zeros(n)
    budget_full[heads] = budget
    relief_full = np.zeros(n)
    relief_full[heads] = budget - B[heads]
    ai = np.flatnonzero(adult)
    hb = B[hh[ai]]
    share = np.where(hb > 0, w_before[ai] / np.maximum(hb, 1e-9), 0.0)
    # households with no money but relief: the head absorbs it
    heads_only = (hb <= 0) & (hh[ai] == ai)
    share = np.where(heads_only, 1.0, share)
    pp.wealth[ai] += relief_full[hh[ai]] * share - spend_full[hh[ai]] * share

    nutr = np.zeros(n)
    nutr[heads] = nutr_h
    warm = np.zeros(n)
    warm[heads] = warm_h
    goods_pc = np.zeros(n)
    goods_pc[heads] = gq / np.maximum(Nh * TPY, 1e-9)
    pp.nutr[:] = np.where(alive, nutr[hh], pp.nutr)
    pp.nutr_yr += pp.nutr / TPY
    cold = alive & (warm[hh] < 0.6) & (S.season == 3)
    pp.health[cold] -= 0.03
    hungry = alive & (pp.nutr < 0.75)
    pp.health[hungry] -= 0.05 * (0.75 - pp.nutr[hungry])
    pp.health[alive & ~hungry] += 0.02
    np.clip(pp.health, 0, 1, out=pp.health)
    living = 0.65 * np.minimum(pp.nutr, 1.1) + 0.1 * np.minimum(warm[hh], 1) \
        + 0.25 * np.log1p(goods_pc[hh] * 6) / np.log(7)
    pp.living[:] = np.where(alive, living, pp.living)


def relief(S, heads, ph, budget, cost):
    """Churches spend part of their tithes feeding the poorest households of their faith."""
    pp = S.pp
    extra = np.zeros(len(heads))
    short = np.maximum(0, cost - budget)
    if not short.any():
        return extra
    rel = pp.religion[heads]
    for ch in S.churches:
        if not ch.alive or ch.cash <= 0:
            continue
        sel = (rel == ch.religion) & (short > 0)
        tot = short[sel].sum()
        if tot <= 0:
            continue
        give = min(ch.cash * 0.25, tot)
        extra[sel] = short[sel] * (give / tot)
        ch.cash -= give
        ch.relief_year = getattr(ch, "relief_year", 0.0) + give
    # the parish poor rate (England's Poor Law of 1601): what the churches can't cover is levied
    # on the well-off of the same province, up to a limit the government allows
    short = np.maximum(0, short - extra)
    if short.any():
        n_prov = S.world.n_prov
        need_p = np.bincount(ph, short, minlength=n_prov)
        thr = 8.0 * S.cpi
        rich = np.flatnonzero(pp.alive & (pp.wealth > thr) & (S.age >= 16))
        if len(rich):
            surplus = pp.wealth[rich] - thr
            rp = pp.prov[rich].astype(np.int64)
            cap_p = np.bincount(rp, surplus, minlength=n_prov) * S.relief_rate[S.prov_owner[np.arange(n_prov)]]
            levy_p = np.minimum(need_p, cap_p)
            tot_sur = np.bincount(rp, surplus, minlength=n_prov)
            pp.wealth[rich] -= surplus * (levy_p / np.maximum(tot_sur, 1e-12))[rp]
            extra += short * (levy_p / np.maximum(need_p, 1e-12))[ph]
            S.poor_rate_year = getattr(S, "poor_rate_year", 0.0) + float(levy_p.sum())
    return extra


def churches_yearly(S):
    """A church lives on its tithes and the rents of its manors. It keeps as many clergy as that
    income will bear, feeds the poor, and what piles up beyond a few years' income it builds with:
    the cathedrals were the great public works of their age, and the money went to masons and
    carters."""
    pp, P = S.pp, S.P
    wage = P["clergy_wage"] * S.cpi
    adult = pp.alive & (S.age >= 16)
    for ch in S.churches:
        if not ch.alive:
            continue
        rev = getattr(ch, "revenue_year", 0.0)
        ch.revenue_last, ch.revenue_year = rev, 0.0
        flock = adult & (pp.religion == ch.religion)
        ch.targets["clergy"] = int(min(0.6 * rev / max(wage, 1e-9), 0.025 * flock.sum()))
        spare = ch.cash - 2.0 * max(rev, 1.0)
        if spare > 0:
            prov = np.bincount(pp.prov[flock], minlength=S.world.n_prov)
            if prov.sum() > 0:
                build = 0.3 * spare
                ch.cash -= build
                p = int(S.rng.choice(len(prov), p=prov / prov.sum()))
                invest_spend(S, p, build)
                ch.built = getattr(ch, "built", 0.0) + build


# ---------------------------------------------------------------- prices
def update_prices(S):
    P = S.P
    S.dem_ema = 0.7 * S.dem_ema + 0.3 * S.dem_now
    S.turn_ema = 0.8 * S.turn_ema + 0.2 * S.sales_tick
    S.sales_tick[:] = 0
    S.work_fill = np.where(S.work_want > 0, 0.8 * S.work_fill + 0.2 * S.work_made / np.maximum(S.work_want, 1e-9),
                           S.work_fill)
    S.work_want[:] = 0
    S.work_made[:] = 0
    S.stock[:, FOOD] *= 1 - 0.4 * P["spoilage"] / S.TPY      # merchants' granaries keep grain better than barns
    target = cover_target(S)
    cover = S.stock / np.maximum(S.dem_ema, 1e-6)
    eps = np.array([P["price_elasticity"][g] for g in GOODS])
    base = np.array([P["base_price"][g] for g in GOODS])
    pt = base * np.power(np.maximum(cover / target, 0.02), -eps)
    pt = np.clip(pt, base * 0.12, base * 9)
    new = np.sqrt(S.price * pt)
    # spatial arbitrage: a market can't sit far below what merchants would pay to carry its goods
    # away (export parity), nor far above what it costs to bring them in (import parity), net of
    # carting, tolls, bandits and war. But only as far as the carts can carry: a valley with ten
    # times the grain its roads can move stays cheap (why frontier farmers made whiskey and fed
    # hogs: a barrel of spirits or a drove of pigs carried the harvest to market in a form worth
    # the journey). As railways raise what can be carried, remote prices are pulled into line.
    cap = getattr(S, "carry_cap", None)
    if cap is not None and P.get("arbitrage", True):
        T = S.world.T
        risk = S.bandit_risk
        for g, gname in enumerate(GOODS):
            p = new[:, g]
            tc = T * P["transport_cost"][gname] * S.border_cost + p[None, :] * (risk[:, None] + risk[None, :])
            net_to = p[None, :] * (1 - SPREAD) - tc                  # [i, j]: i's goods sold in j
            landed = p[:, None] * (1 + SPREAD) + tc                  # [j, i]: j's goods landed in i
            np.fill_diagonal(net_to, -np.inf)
            np.fill_diagonal(landed, np.inf)
            if gname == "food":
                net_to[S.export_ban, :] = -np.inf
                landed[S.export_ban, :] = np.inf
            dem = S.dem_ema[:, g]
            spare = np.maximum(0, S.stock[:, g] - 1.5 * dem)         # what a market could send away
            lack = np.maximum(0, 1.5 * dem - S.stock[:, g])          # what it could take in
            # a distant price only matters as far as that market could really take the surplus (a
            # hamlet paying famine prices for a sack of grain doesn't lift the price of a county's
            # harvest), or really supply the want (an empty granary caps nobody's price)
            takes = np.clip(2.0 * dem[None, :] / np.maximum(spare[:, None], 1e-9), 0, 1)       # [i, j]
            gives = np.clip(spare[:, None] / np.maximum(lack[None, :], 1e-9), 0, 1)            # [j, i]
            lift = np.where(np.isfinite(net_to), np.maximum(0, 0.9 * net_to - p[:, None]) * takes, 0).max(1)
            press = np.where(np.isfinite(landed), np.maximum(0, p[None, :] - 1.1 * landed) * gives, 0)
            src = press.argmax(0)
            press = press.max(0)
            w_lo = np.clip(cap / np.maximum(spare * p, 1e-9), 0, 1)
            w_hi = np.clip(cap[src] / np.maximum(lack * p, 1e-9), 0, 1)
            new[:, g] = p + 0.5 * (lift * w_lo - press * w_hi)
    S.price = new


def settle_public_money(S):
    """Taxes reach treasuries; corrupt officials pocket their skim; tithes reach churches."""
    for i, st in enumerate(S.states):
        if st.alive:
            st.cash += S.tax_by_state[i]
            st.revenue_year = getattr(st, "revenue_year", 0.0) + S.tax_by_state[i]
    pp = S.pp
    off = np.flatnonzero(pp.alive & (pp.occ == OCC["official"]))
    if len(off) and S.skim_by_prov.sum() > 0:
        cnt = np.bincount(pp.prov[off], minlength=S.world.n_prov)
        np.add.at(pp.wealth, off, S.skim_by_prov[pp.prov[off]] / np.maximum(cnt[pp.prov[off]], 1))
        S.skim_year += S.skim_by_prov
    for r, ch in enumerate(S.churches):
        ch.cash += S.tithe_by_rel[r]
        ch.revenue_year = getattr(ch, "revenue_year", 0.0) + S.tithe_by_rel[r]


def pay_wages(S):
    """Everyone with an employer is paid this tick, as far as the employer's cash allows.
    Firms pay their own wage; states and churches pay by occupation."""
    pp, TPY = S.pp, S.TPY
    emp = np.flatnonzero(pp.alive & (pp.employer >= 0))
    S.unpaid = np.zeros(pp.n, bool)
    if len(emp) == 0:
        return
    org = pp.employer[emp]
    occ = pp.occ[emp]
    firm_wage, is_firm = S.firm_wage_arr()
    wage = np.where(is_firm[org], firm_wage[org], S.occ_wage[occ])
    wage = np.where(is_firm[org] & (occ == OCC["technologist"]), wage * 2.2, wage)
    wage = np.where(pp.court[emp], S.P["official_wage"] * 2.0, wage)
    wage = np.where(pp.levy[emp] >= 0, S.P["levy_pay"] * wage, wage)       # a levied man is fed, not salaried
    owed = wage / TPY
    bill = np.bincount(org, owed, minlength=len(S.orgs))
    frac = np.ones(len(S.orgs))
    for oid in np.flatnonzero(bill > 0):
        o = S.orgs[oid]
        avail = max(0.0, o.cash)
        if o.kind == "state" and o.cash < bill[oid]:
            avail = max(0.0, o.cash + S.borrow(o, bill[oid] - o.cash))
        frac[oid] = min(1.0, avail / bill[oid])
        o.cash -= bill[oid] * frac[oid]
        o.paid_frac = 0.8 * getattr(o, "paid_frac", 1.0) + 0.2 * frac[oid]
        if o.kind == "state":
            o.arrears = 1 - frac[oid]
        elif o.kind == "firm":
            o.rev_year = getattr(o, "rev_year", 0.0) - bill[oid] * frac[oid]
    paid = owed * frac[org]
    credit_income(S, emp, paid)
    S.unpaid[emp] = frac[org] < 0.7
