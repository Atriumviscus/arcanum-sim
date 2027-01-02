"""Organizations: states, noble houses, firms, churches, academies, bandit gangs, rebel bands and parties.

There are thousands at most, so each is a normal Python object with real agency. People
belong to them through columns in the people arrays (`employer`, `party`)."""

from dataclasses import dataclass, field


@dataclass
class Org:
    id: int
    kind: str
    name: str
    founded: int                 # year
    cash: float = 0.0
    alive: bool = True
    leader: int = -1             # pid
    ended: int = -1              # year it dissolved


@dataclass
class State(Org):
    gov: str = "Monarchy"
    capital: int = 0             # province index
    house: int = -1              # ruling house (monarchy, junta, warlord)
    religion: int = 0            # state religion
    tax_rate: float = 0.10
    serfdom: bool = True
    schooling: float = 0.1
    mage_policy: int = 0         # 0 tolerate/employ, 1 zoning, 2 expulsion
    debt: float = 0.0
    arrears: float = 0.0         # share of last tick's wages left unpaid
    legitimacy: float = 0.5
    council: list = field(default_factory=list)      # pids
    generals: list = field(default_factory=list)     # pids
    levers: dict = field(default_factory=dict)       # technology multipliers
    known: set = field(default_factory=set)          # known invention ids
    wars: set = field(default_factory=set)           # state ids at war with
    exhaustion: dict = field(default_factory=dict)   # war weariness per enemy
    color: tuple = (0.5, 0.5, 0.5)
    budget_mil: float = 0.5      # share of spending on the army
    targets: dict = field(default_factory=dict)      # desired soldiers/officials/clergy
    magic_damage: list = field(default_factory=list) # factory damage blamed on mages, per year
    persecutes: int = -1         # religion being persecuted, or -1
    grain_ban: bool = False
    reign_start: int = 0
    ruler_title: str = ""
    lineage: str = ""            # how this state came to be
    granary: float = 0.0         # state food reserve
    unpaid_years: int = 0
    bonds: dict = field(default_factory=dict)        # lender pid -> amount owed
    # crown and nobility
    law: str = "primogeniture"   # how titles pass: primogeniture / agnatic / partible / elective / arcane
    authority: float = 0.5       # crown authority: 0 = the magnates rule their own lands, 1 = absolute
    regent: int = -1             # pid of the regent while the ruler is a child
    war_goal: dict = field(default_factory=dict)     # enemy state -> what this war is about
    regnal: dict = field(default_factory=dict)       # given name -> how many rulers have borne it
    estates_year: int = -999     # last time the estates were asked for money


@dataclass
class House(Org):
    """A noble house: a family that holds land and titles, keeps armed retainers, marries for
    advantage and remembers its claims. Its treasury pays the retinue; its head speaks for it."""
    hid: int = -1                # the house number carried by its members (people.house)
    seat: int = -1               # province of its chief holding
    realm: int = -1              # state it owes allegiance to
    loyalty: float = 0.6         # to the crown
    prestige: float = 0.0
    origin: str = ""             # how it rose
    targets: dict = field(default_factory=dict)      # retainers wanted
    allies: dict = field(default_factory=dict)       # other house hid -> year of the last marriage tie
    feuds: dict = field(default_factory=dict)        # other house hid -> year the feud began
    revolt: int = -1             # band id while in arms against the crown
    levy_year: float = 0.0       # rents set aside for the retinue this year
    levy_last: float = 0.0
    lands: float = 0.0           # manor shares held, all members together
    counties: int = 0
    rank: int = 2                # highest rank held by a living member
    extinct: int = -1
    mage: bool = False           # a lineage of mages (Mage-ruled realms)
    grudge: float = 0.0          # injuries done by the crown: unconsented taxes, slights, confiscations


@dataclass
class Firm(Org):
    owner: int = -1              # pid (or -1 for state-owned)
    owner_state: int = -1        # state id for state firms
    sector: str = "workshop"     # workshop / iron / coal / gold
    prov: int = 0
    cell: int = 0
    deposit: int = -1
    capacity: int = 5            # jobs
    wage: float = 1.3
    condition: float = 1.0       # machines; magic and rioters wear it down
    mechanization: float = 0.0   # 0 = hand tools; grows with technology; more = more sensitive to magic
    profit_hist: list = field(default_factory=list)
    output_last: float = 0.0
    vacancies: int = 0
    losses: int = 0


@dataclass
class Church(Org):
    religion: int = 0
    targets: dict = field(default_factory=dict)


@dataclass
class Academy(Org):
    site: int = 0
    cell: int = 0
    knowledge: float = 0.0       # arcane research accumulated
    spells: set = field(default_factory=set)


@dataclass
class Band(Org):
    """Any group that organizes people outside the state: bandit gang, rebel army, party, militia."""
    goal: str = "loot"           # loot / secede / seize / revolution / warlord / mage_coup
    ideology: str = "none"
    prov: int = 0                # home province
    target: int = -1             # state it fights
    held: set = field(default_factory=set)   # provinces it controls
    held_since: dict = field(default_factory=dict)
    peak: int = 0                # most members it ever had
    started_tick: int = 0
    claim: str = ""              # what it claims to be (for the chronicle)
