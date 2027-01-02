"""Name generators. Names are derived from ids with a hash, so nothing has to be stored:
the same person, house or place always gets the same name in a given world."""

import hashlib

GIVEN_M_A = ["Al", "Bran", "Cor", "Dav", "Ed", "Fen", "Gar", "Hal", "Iv", "Jor", "Kel", "Lor",
             "Mar", "Nor", "Os", "Per", "Ras", "Sev", "Tor", "Ul", "Var", "Wil", "Yor", "Zan"]
GIVEN_M_B = ["ric", "an", "or", "us", "en", "ald", "win", "mund", "ard", "ian", "eth", "o"]
GIVEN_F_A = ["Ae", "Bel", "Cyr", "Del", "El", "Fae", "Gwen", "Hel", "Is", "Jes", "Lia", "Mir",
             "Ny", "Ol", "Ra", "Sel", "Tes", "Ula", "Ve", "Wyn", "Ys", "Zel", "Ama", "Ori"]
GIVEN_F_B = ["a", "ine", "wen", "ra", "ith", "elle", "ia", "is", "ora", "ys", "ane", "ette"]
HOUSE_A = ["Ash", "Black", "Cinder", "Dusk", "Ember", "Frost", "Gloam", "Haw", "Iron", "Lark",
           "Mire", "Night", "Oak", "Raven", "Silver", "Thorn", "Vale", "Wyrm", "Grey", "Stone",
           "Gold", "Hollow", "Marsh", "Red", "Salt", "Storm", "Wolf", "Elder", "High", "Brook"]
HOUSE_B = ["wood", "crest", "mere", "hollow", "fell", "ward", "vane", "brook", "spire", "holm",
           "ford", "gate", "ley", "wick", "stead", "more", "dale", "burn", "cote", "ridge"]
PLACE_A = ["Ash", "Bryn", "Cal", "Dorn", "Eld", "Fal", "Gul", "Hel", "Ist", "Kar", "Lys", "Mor",
           "Nor", "Os", "Pel", "Rhun", "Sar", "Tal", "Ulm", "Vor", "Wes", "Yl", "Bel", "Cyr",
           "Dur", "Esk", "Har", "Kel", "Mal", "Ost", "Quel", "Ren", "Sil", "Thal", "Var", "Zor"]
PLACE_B = ["mark", "varen", "gard", "heim", "oria", "enne", "ost", "wald", "mere", "dun",
           "holt", "ford", "wick", "stad", "rhea", "aine", "ovia", "thal", "burg", "esse"]
FAITH_A = ["Aur", "Sol", "Ves", "Ith", "Mor", "Cael", "Ny", "Thal", "Zor", "Eb"]
FAITH_B = ["ism", "ite Faith", "ian Church", "ic Way", "arian Rite", "ene Covenant"]
ACADEMY_A = ["Spire", "College", "Lyceum", "Athenaeum", "Conservatory", "Sanctum"]


def _h(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


def pick(lst, *parts):
    return lst[_h(*parts) % len(lst)]


def given_name(seed, pid, female):
    if female:
        return pick(GIVEN_F_A, seed, "gfa", pid) + pick(GIVEN_F_B, seed, "gfb", pid)
    return pick(GIVEN_M_A, seed, "gma", pid) + pick(GIVEN_M_B, seed, "gmb", pid)


def house_name(seed, house, k=0):
    if k:
        return pick(HOUSE_A, seed, "ha", house, k) + pick(HOUSE_B, seed, "hb", house, k)
    return pick(HOUSE_A, seed, "ha", house) + pick(HOUSE_B, seed, "hb", house)


# ---- heraldry and mottos for the great houses (drawn by the viewer)
TINCTURES = ["or", "argent", "gules", "azure", "vert", "sable", "purpure"]       # 2 metals, 5 colours
ORDINARIES = ["plain", "pale", "fess", "bend", "chevron", "cross", "saltire", "chief", "quarterly", "bordure",
              "per pale", "per fess", "paly", "barry"]
CHARGES = ["none", "none", "star", "crescent", "ring", "lozenge", "tower", "crown", "wyrm", "flame", "key", "tree"]
MOTTO_A = ["Steadfast", "Unbowed", "Patient", "First", "Ever", "Silent", "Bright", "Bound", "True", "Fearless",
           "Watchful", "Unbroken", "Proud", "Faithful", "Last"]
MOTTO_B = ["in winter", "in ruin", "to the oath", "before the storm", "among wolves", "in the dark", "to the end",
           "by iron", "through fire", "at the ford", "against the tide", "under the crown", "beyond the wall",
           "in famine and feast", "to our own"]
MOTTO_C = ["By iron and oath", "We remember", "Hold the ford", "Ash before dishonour", "The hearth endures",
           "What we take, we keep", "Neither crown nor chain", "Our word, our wall", "Harvest follows the sword",
           "Kings pass; we remain", "No oath unpaid", "From the ley, light", "Blood before gold", "Take root"]


def arms(seed, house):
    """A coat of arms that follows the rule of tinctures: metal on colour or colour on metal."""
    h = _h(seed, "arms", house)
    metal = h % 2
    colour = 2 + (h >> 3) % 5
    field, fig = (metal, colour) if (h >> 7) % 2 else (colour, metal)
    ordinary = (h >> 9) % len(ORDINARIES)
    charge = (h >> 14) % len(CHARGES)
    charge_t = field if ordinary in (2, 5, 7) and (h >> 19) % 2 else fig
    return [int(field), int(ordinary), int(fig), int(charge), int(charge_t)]


def motto(seed, house):
    h = _h(seed, "motto", house)
    if h % 5 < 2:
        return MOTTO_C[(h >> 4) % len(MOTTO_C)]
    return f"{MOTTO_A[(h >> 4) % len(MOTTO_A)]} {MOTTO_B[(h >> 9) % len(MOTTO_B)]}"


def place_name(seed, key):
    return pick(PLACE_A, seed, "pa", key) + pick(PLACE_B, seed, "pb", key)


def faith_name(seed, key):
    return pick(FAITH_A, seed, "fa", key) + pick(FAITH_B, seed, "fb", key)


def academy_name(seed, key, place):
    return f"{pick(ACADEMY_A, seed, 'ac', key)} of {place}"


def ordinal(n):
    return {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII",
            9: "IX", 10: "X", 11: "XI", 12: "XII"}.get(n, str(n))
