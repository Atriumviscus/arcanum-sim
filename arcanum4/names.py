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


def house_name(seed, house):
    return pick(HOUSE_A, seed, "ha", house) + pick(HOUSE_B, seed, "hb", house)


def place_name(seed, key):
    return pick(PLACE_A, seed, "pa", key) + pick(PLACE_B, seed, "pb", key)


def faith_name(seed, key):
    return pick(FAITH_A, seed, "fa", key) + pick(FAITH_B, seed, "fb", key)


def academy_name(seed, key, place):
    return f"{pick(ACADEMY_A, seed, 'ac', key)} of {place}"


def ordinal(n):
    return {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII",
            9: "IX", 10: "X", 11: "XI", 12: "XII"}.get(n, str(n))
