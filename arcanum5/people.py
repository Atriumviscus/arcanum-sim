"""Everyone alive, stored as columns: one numpy array per attribute ("struct of arrays").

Row i of every array is the same person. A rule is written once and applied to everyone:

    poor = people.wealth < 1
    people.griev[poor] += 0.05

People who die during a year are marked alive=False and removed at year end (compact()).
References between people (mother, spouse, patron, ...) use the permanent `pid`, never the
row number, so they stay valid when rows move. pids only grow, so `pid` stays sorted and
idx() finds rows by binary search."""

import numpy as np

from .config import SKILLS, TRAUMA

# name, dtype, default
FIELDS = [
    ("pid", np.int64, -1), ("alive", np.bool_, True), ("female", np.bool_, False),
    ("birth", np.int32, 0),                     # tick of birth (ticks before the start are negative)
    ("x", np.int16, 0), ("y", np.int16, 0), ("prov", np.int16, 0),
    ("mother", np.int64, -1), ("father", np.int64, -1), ("spouse", np.int64, -1),
    ("house", np.int32, -1),
    # inherited
    ("attune", np.float32, 0.0), ("ingen", np.float32, 0.0),
    ("H", np.float32, 0.0), ("E", np.float32, 0.0), ("X", np.float32, 0.0),
    ("A", np.float32, 0.0), ("C", np.float32, 0.0), ("O", np.float32, 0.0),
    ("amb", np.float32, 0.0),
    # durable state
    ("health", np.float32, 1.0), ("nutr", np.float32, 1.0), ("nutr_yr", np.float32, 0.0),
    ("child_nutr", np.float32, 1.0), ("iq", np.float32, 0.0), ("edu", np.float32, 0.0),
    ("occ", np.int8, 0), ("employer", np.int32, -1), ("income", np.float32, 0.0),
    ("last_income", np.float32, 0.0), ("wealth", np.float32, 0.0),
    ("store", np.float32, 0.0), ("fstore", np.float32, 0.0),   # household grain and firewood kept back
    ("religion", np.int8, 0), ("piety", np.float32, 0.5),
    ("ideology", np.int8, 0), ("ideo", np.float32, 0.0),
    # beliefs and mood
    ("trust", np.float32, 0.3), ("griev", np.float32, 0.0), ("anger", np.float32, 0.0),
    ("fear", np.float32, 0.0), ("happy", np.float32, 0.0), ("expect", np.float32, 0.8),
    ("living", np.float32, 0.8),
    ("loy_state", np.float32, 0.5), ("loy_patron", np.float32, 0.0), ("patron", np.int64, -1),
    ("party", np.int32, -1),                    # rebel band, party, gang or militia membership
    # magic and status
    ("study", np.float32, 0.0), ("power", np.float32, 0.0), ("rep", np.float32, 0.0),
    ("court", np.bool_, False),                 # mage in state service
    ("active", np.int8, 0),                     # this tick: 0 calm, 1 protesting, 2 rioting, 3 armed
    ("kills", np.int16, 0), ("notable", np.bool_, False),
    # nobility: born or married into a titled house; rank 0 none, 1 kin, 2 lord of a manor,
    # 3 count, 4 duke (several counties), 5 sovereign
    ("noble", np.bool_, False), ("rank", np.int8, 0),
    ("levy", np.int8, -1),                      # called out to fight: the trade he goes back to (-1: not levied)
    ("lx", np.int16, 0), ("ly", np.int16, 0),   # ...and where he came from
]
MATRIX_FIELDS = [("skill", np.float32, len(SKILLS)), ("trauma", np.uint8, len(TRAUMA))]


class People:
    def __init__(self):
        self.n = 0
        self.next_pid = 0
        for name, dt, _ in FIELDS:
            setattr(self, name, np.zeros(0, dt))
        for name, dt, k in MATRIX_FIELDS:
            setattr(self, name, np.zeros((0, k), dt))

    def add(self, k, **cols):
        """Append k people. Columns not given get their defaults. Returns the new row indices."""
        start = self.n
        for name, dt, default in FIELDS:
            if name == "pid":
                new = np.arange(self.next_pid, self.next_pid + k, dtype=dt)
            elif name in cols:
                new = np.broadcast_to(np.asarray(cols[name]).astype(dt), (k,)).copy()
            else:
                new = np.full(k, default, dt)
            setattr(self, name, np.concatenate([getattr(self, name), new]))
        for name, dt, w in MATRIX_FIELDS:
            new = np.asarray(cols[name], dt) if name in cols else np.zeros((k, w), dt)
            setattr(self, name, np.concatenate([getattr(self, name), new]))
        self.next_pid += k
        self.n += k
        return np.arange(start, start + k)

    def compact(self):
        """Remove everyone who died this year."""
        keep = self.alive
        if keep.all():
            return
        for name, _, _ in FIELDS:
            setattr(self, name, getattr(self, name)[keep])
        for name, _, _ in MATRIX_FIELDS:
            setattr(self, name, getattr(self, name)[keep])
        self.n = int(keep.sum())

    def idx(self, pids):
        """Row of each living person with these pids; -1 for the dead or unknown."""
        pids = np.asarray(pids, np.int64)
        if self.n == 0:
            return np.full(pids.shape, -1, np.int64)
        pos = np.clip(np.searchsorted(self.pid, pids), 0, self.n - 1)
        ok = (pids >= 0) & (self.pid[pos] == pids) & self.alive[pos]
        return np.where(ok, pos, -1)

    def one(self, pid):
        """Row of one person, or -1."""
        if pid is None or pid < 0:
            return -1
        return int(self.idx(np.array([pid]))[0])
