"""Settings and data tables for Arcanum v5.

Everything you might want to tune lives here. Numbers are per year unless a name says otherwise.
The simulation steps in "ticks" (seasons by default); rates are converted inside the code."""

PARAMS = dict(
    # ---------------- World ----------------
    seed=7,
    width=96, height=64,
    land_fraction=0.55,
    noise_scale=0.045,          # smaller = bigger landmasses
    cells_per_province=40,      # province size; ~85 provinces on the default map
    realms=7,                   # states at the start
    religions=3,
    ley_sites=6,
    deposit_count=dict(iron=40, coal=45, gold=8),   # deposits on a default-sized map (scaled with land)
    visible_at_start=0.25,      # share of deposits already known in 1750

    # ---------------- Time ----------------
    settle_years=40,            # the economy runs this long before history starts, so prices, trades and
                                # wages begin at rest (nobody ages, fights or invents meanwhile)
    start_year=1400,            # 1400 (the default: six centuries) or 1750 (the shorter, later history);
                                # the start year picks a preset from ERA_PRESETS below
    years=250,
    ticks_per_year=4,           # seasons; harvest comes in the autumn tick
    harvest_tick=2,

    # ---------------- People ----------------
    start_population=40000,
    heritability=dict(attune=0.6, ingen=0.5, personality=0.4),
    mage_z=2.3,                 # top ~1% are mages
    minor_z=1.9,                # next ~1.7% are minor talents
    marriage_rate=0.25,
    fertility=0.42,             # yearly birth chance for a married woman 16-45 with full nutrition
    # couples stop having children once they have the family they want: floor + extra * e^(-edu_decay * years
    # of schooling) * town (off the farm) * health_lever^-health (less hoarding as children stop dying).
    # Early on few reach it; schooling, towns and medicine bring it towards two.
    desired_family=dict(floor=1.4, extra=4.0, edu_decay=0.2, town=0.6, health=0.6),
    mortality_infant=0.22,      # Siler model: infant hazard
    mortality_adult=0.008,      # background hazard
    mortality_old=0.00035,      # old-age hazard at age 0 (grows ~9%/yr of age)
    hunger_mortality=4.0,       # mortality multiplier grows as exp(this * food shortfall)
    switch_rate=0.05,           # yearly share of adults who reconsider their occupation
    tech_threshold=2.0,         # ingenuity + opportunity needed to become a technologist
    migration_rate=0.03,        # baseline yearly chance a household considers moving

    # ---------------- Economy ----------------
    food_surplus=1.35,          # 1750 farms produce this much more food than people need
    farm_exponent=0.65,         # diminishing returns to labor on a cell (Malthus)
    rent_rate=0.20,             # share of the harvest paid to landlords
    serf_rent_rate=0.35,
    tithe=0.04,
    harvest_wage=0.08,
    emigration=0.02,            # yearly chance a hard-pressed household near the sea emigrates          # share of the harvest paid in grain to the hands who bring it in
    spoilage=0.15,              # yearly loss of stored food
    craft_output=1.6,           # goods per craftsman per year at skill 1
    workshop_output=3.0,        # goods per worker per year in a workshop before machines
    mine_output=dict(iron=2.0, coal=3.0, gold=0.25),
    gold_value=12.0,            # crowns a unit of gold mints into
    capital_per_job=6.0,        # crowns of capital needed per job created
    trade_intensity=0.5,       # how fast merchants close price gaps
    transport_cost=dict(food=0.02, fuel=0.03, iron=0.025, goods=0.012),   # crowns per unit per cost unit
    price_elasticity=dict(food=1.3, fuel=0.6, iron=0.5, goods=0.5),   # grain: a tenth short, a quarter dearer (King's law)
    base_price=dict(food=1.0, fuel=0.5, iron=2.0, goods=1.2),
    goods_need=0.12,            # clothes, pots and tools a person must replace each year
    goods_propensity=0.25,      # share of spare wealth spent on goods per year
    service_propensity=0.15,    # share of spare wealth spent on servants, shops and other services per year
    entrepreneur_wealth=25.0,   # wealth needed to found a firm

    # ---------------- States ----------------
    tax_rate=0.10,
    soldier_wage=1.6,
    official_wage=2.6,
    clergy_wage=1.5,
    scholar_wage=2.4,
    reach_scale=55.0,           # transport cost at which state control falls to ~37%
    officials_per_capita=0.004, # officials needed per person for full administrative control
    soldiers_per_capita=0.015,  # starting army size

    # ---------------- Crown and nobility ----------------
    manor_size=110,             # people per manor: a province has 1-5 manors
    # who holds the land under each kind of government (shares of a province; the rest are the
    # manors of noble houses). "free" villages pay no rent.
    land_mix={"Monarchy": dict(church=0.20, crown=0.10, free=0.15),
              "Theocracy": dict(church=0.45, crown=0.10, free=0.15),
              "Mage-ruled": dict(church=0.05, crown=0.15, free=0.15),
              "Council": dict(church=0.15, crown=0.05, free=0.40),
              "Junta": dict(church=0.15, crown=0.15, free=0.20),
              "Warlord": dict(church=0.10, crown=0.30, free=0.15),
              "Commune": dict(church=0.0, crown=0.0, free=1.0)},
    royal_demesne=0.15,         # share of provinces (besides the capital) the crown holds directly
    retinue_share=0.30,         # share of a lord's rents that keeps his armed retainers
    count_cut=0.12,             # a count's due from the manors of his county (shrinks as the crown grows)
    crown_authority=0.55,       # how far the crown already overrides its magnates at the start (0-1)
    succession_laws=dict(primogeniture=0.5, agnatic=0.25, partible=0.1, elective=0.15),
    levy_rate=0.12,             # share of the able men on his lands a lord can call out to fight
    levy_pay=0.4,               # what a levied man costs to keep in the field, as a share of a soldier's wage
    noble_revolt=1.0,           # how readily disloyal magnates rise (multiplier)
    claim_wars=1.0,             # how readily rulers press claims (multiplier)

    # ---------------- Unrest & violence ----------------
    homicide_base=0.0008,      # yearly chance an average adult attacks someone, before modifiers
    kill_share=0.25,            # share of attacks that kill
    crowd_min=6,                # people needed for a crowd in a cell
    crowd_share=0.15,           # ...and at least this share of the cell's adults
    repression_lethality=0.12,
    rebellion_caution=1.2,      # rebels need support this many times the force against them

    # ---------------- Magic ----------------
    power_steepness=1.5,
    study_to_double=20,
    apprentice_bonus=0.15,
    destabilize=0.05,           # machine condition lost per year per unit of nearby magic per unit of mechanization
    predation_rate=0.03,        # share of nearby wealth a predatory master takes per tick
    healer_care=0.12,           # mortality reduction near a healer

    # ---------------- Technology ----------------
    invention_rate=0.03,        # attempts per year per research-capable person (weighted by quality)
    diffusion=0.04,             # base yearly chance a neighbor learns an invention

    # ---------------- The world at the start (see ERA_PRESETS) ----------------
    occ_start=dict(farmer=0.72, craftsman=0.09, merchant=0.024, landlord=0.007, clergy=0.013, scholar=0.003,
                   technologist=0.002, bandit=0.005, idle=0.03, servant=0.06),
    govs_start=["Monarchy", "Mage-ruled", "Council", "Monarchy", "Theocracy", "Monarchy", "Monarchy",
                "Council", "Monarchy", "Monarchy", "Mage-ruled", "Monarchy"],
    edu_scale=1.0,              # starting years of schooling by station, relative to 1750
    wealth_scale=1.0,
    schooling_scale=1.0,        # how far states fund schools before printing and cheap books (1 = the table)
    first_workshops=0.45,       # share of provinces that start with a workshop
    first_mines=0.6,            # share of known deposits already worked
    tier1_known=True,           # the press, the musket, the pump... already known at the start
    invention_mag=(0.01, 0.0045, 10),   # how much an invention moves its levers: base, per tier of its parts, cap
    know_floor=1.0,             # how much of an inventor's effort bears fruit before print, post and learned
                                # societies let him build on others' work (rises to 1 with the info lever)
    plague=False,               # the recurring plague of 1350-1700, fading as quarantine and sanitation improve

    # ---------------- Output ----------------
    snapshot_years=25,          # how often to store map snapshots for the report
)

# What the world is like in the first year. The start year picks one; anything passed to Sim()
# explicitly wins over the preset.
ERA_PRESETS = {
    # After the great plague: four people in five on the land, thin crowns, mighty lords, few who
    # can read, no guns worth the name, no printing. Everything later has to be found.
    1400: dict(
        years=600,
        start_population=9000,
        # (farm servants and day-labourers are counted with the servants: on the land all the same)
        occ_start=dict(farmer=0.67, craftsman=0.09, merchant=0.012, landlord=0.007, clergy=0.018, scholar=0.0015,
                       technologist=0.0, bandit=0.006, idle=0.03, servant=0.13),
        govs_start=["Monarchy", "Monarchy", "Council", "Monarchy", "Theocracy", "Monarchy", "Mage-ruled",
                    "Monarchy", "Council", "Monarchy", "Monarchy", "Mage-ruled"],
        food_surplus=1.15,
        goods_need=0.06, goods_propensity=0.15,     # people owned little: a cloak, a pot, a knife
        edu_scale=0.5, wealth_scale=0.6, schooling_scale=0.25,
        soldiers_per_capita=0.004, officials_per_capita=0.0015,
        tax_rate=0.06,
        crown_authority=0.30,
        succession_laws=dict(primogeniture=0.40, agnatic=0.25, partible=0.15, elective=0.20),
        visible_at_start=0.12, first_workshops=0.06, first_mines=0.4,
        tier1_known=False, know_floor=0.15, invention_mag=(0.003, 0.002, 12),
        soldier_wage=3.2,       # a man-at-arms with horse and harness cost several labourers' wages
        levy_pay=0.25,
        plague=True,
        homicide_base=0.0014,
        snapshot_years=50,
    ),
    # The eve of industry: the world v4 started in.
    1750: dict(years=250, start_population=20000),
}


def era_of(start_year):
    return 1400 if start_year < 1600 else 1750


OCCUPATIONS = ["child", "farmer", "laborer", "craftsman", "merchant", "clergy", "soldier", "official",
               "scholar", "technologist", "owner", "landlord", "bandit", "apprentice", "mage", "healer",
               "battlemage", "idle", "servant"]
OCC = {name: i for i, name in enumerate(OCCUPATIONS)}

SKILLS = ["farm", "craft", "martial", "admin", "commerce", "scholar", "faith", "arcane"]
SK = {name: i for i, name in enumerate(SKILLS)}

TRAUMA = ["violence", "assault", "bereaved", "famine", "displaced", "magic"]
TR = {name: i for i, name in enumerate(TRAUMA)}

GOODS = ["food", "fuel", "iron", "goods"]
GD = {name: i for i, name in enumerate(GOODS)}

IDEOLOGIES = ["none", "traditionalist", "liberal", "socialist", "zealot", "arcanist"]
ID = {name: i for i, name in enumerate(IDEOLOGIES)}

# How each kind of government behaves. Edit freely.
#   succession:   who rules next
#   serfdom:      whether peasants start tied to the land
#   schooling:    0-1, how much the state funds schools
#   factories:    free / charter (needs a license) / banned / state (the state founds them)
#   mage_policy:  employ / rule / escalate (tolerate until mages wreck industry) / expel
#   land:         who collects rents
#   repression:   baseline taste for force over concessions
GOVERNMENTS = {
    "Monarchy":   dict(relief=0.004, succession="hereditary", serfdom=True, schooling=0.10, factories="charter",
                       mage_policy="employ", land="nobles", repression=0.55, color="#c9a227"),
    "Mage-ruled": dict(relief=0.0015, succession="strongest_mage", serfdom=True, schooling=0.0, factories="banned",
                       mage_policy="rule", land="mages", repression=0.65, color="#6a1b9a"),
    "Council":    dict(relief=0.006, succession="council", serfdom=False, schooling=0.40, factories="free",
                       mage_policy="escalate", land="private", repression=0.45, color="#3a6ea5"),
    "Commune":    dict(relief=0.02, succession="party", serfdom=False, schooling=0.80, factories="state",
                       mage_policy="expel", land="collective", repression=0.60, color="#c62828"),
    "Theocracy":  dict(relief=0.006, succession="church", serfdom=True, schooling=0.20, factories="charter",
                       mage_policy="expel", land="church", repression=0.60, color="#ef6c00"),
    "Junta":      dict(relief=0.002, succession="strongman", serfdom=False, schooling=0.10, factories="charter",
                       mage_policy="employ", land="private", repression=0.75, color="#455a64"),
    "Warlord":    dict(relief=0.0, succession="strongman", serfdom=False, schooling=0.0, factories="free",
                       mage_policy="employ", land="seized", repression=0.85, color="#6d4c41"),
}
GOV_ORDER = list(GOVERNMENTS)

# The government a successful revolution installs, by the vanguard's ideology.
IDEOLOGY_GOVERNMENT = {"traditionalist": "Monarchy", "liberal": "Council", "socialist": "Commune",
                       "zealot": "Theocracy", "arcanist": "Mage-ruled"}
