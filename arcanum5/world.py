"""The physical world: terrain, rivers, provinces, hidden resources, academies' ley sites, and
what it costs to move goods between provinces.

Cells are addressed either as (x, y) or as one flat index c = x * height + y."""

import heapq
import math

import numpy as np
import opensimplex
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from . import names

SEA, PLAINS, FOREST, HILLS, MOUNTAINS, DESERT = range(6)
TERRAIN_NAMES = ["sea", "plains", "forest", "hills", "mountains", "desert"]
CELL_COST = np.array([0.22, 1.0, 1.6, 2.2, 5.0, 1.8])   # sea = shipping
RIVER_COST = 0.35
DEPOSIT_KINDS = ["iron", "coal", "gold"]
NEIGH8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def fbm(xs, ys, octaves=5, offset=0.0):
    total = np.zeros((len(xs), len(ys)))
    amp, freq, norm = 1.0, 1.0, 0.0
    for _ in range(octaves):
        total += amp * opensimplex.noise2array(xs * freq + offset, ys * freq + offset).T
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


def box_sum(a, r):
    """Sum over each cell's (2r+1) x (2r+1) neighborhood (fast, via cumulative sums)."""
    p = np.pad(np.asarray(a, float), ((r + 1, r), (r + 1, r)))
    s = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


def grid_graph(W, H, cost, passable):
    """Sparse graph of 8-neighbor moves; edge weight = mean cell cost x step length."""
    idx = np.arange(W * H).reshape(W, H)
    rows, cols, vals = [], [], []
    for dx, dy in NEIGH8:
        sx = slice(max(0, -dx), W - max(0, dx))
        sy = slice(max(0, -dy), H - max(0, dy))
        tx = slice(max(0, dx), W - max(0, -dx))
        ty = slice(max(0, dy), H - max(0, -dy))
        s, t = idx[sx, sy].ravel(), idx[tx, ty].ravel()
        ok = passable[s] & passable[t]
        s, t = s[ok], t[ok]
        step = 1.4142 if dx and dy else 1.0
        rows.append(s)
        cols.append(t)
        vals.append(0.5 * (cost[s] + cost[t]) * step)
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(W * H, W * H))


class World:
    def __init__(self, P, rng):
        self.P = P
        self.W, self.H = W, H = P["width"], P["height"]
        self.seed = P["seed"]
        opensimplex.seed(P["seed"])
        sc = P["noise_scale"]
        self.xs, self.ys = np.arange(W) * sc, np.arange(H) * sc
        gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
        self.gx, self.gy = gx, gy

        elev = fbm(self.xs, self.ys, 6)
        cx, cy = (W - 1) / 2, (H - 1) / 2
        edge = np.maximum(np.abs(gx - cx) / cx, np.abs(gy - cy) / cy)
        elev = elev - 0.65 * edge ** 3
        sea_level = np.quantile(elev, 1 - P["land_fraction"])
        land = elev > sea_level
        # Drop specks of land too small to hold a province.
        lab, n = ndimage.label(land, structure=np.ones((3, 3)))
        sizes = ndimage.sum(land, lab, range(1, n + 1))
        for i, s in enumerate(sizes, start=1):
            if s < P["cells_per_province"] * 0.6:
                land[lab == i] = False
        self.land = land
        self.elev = np.where(land, (elev - sea_level) / (elev.max() - sea_level), 0.0)
        m = fbm(self.xs, self.ys, 4, offset=97.0)
        self.moist = (m - m.min()) / (m.max() - m.min())

        self._rivers()
        self._terrain()
        self._provinces(rng)
        self._deposits(rng)
        self._ley(rng)
        self.road = np.zeros(self.n_prov)
        self.works = np.zeros(self.n_prov)        # roads and canals paid for by the state
        self.rail = np.zeros(self.n_prov, bool)
        self.land_lever = 1.0
        self.water_lever = 1.0
        self.update_transport()

    # ------------------------------------------------------------------ rivers
    def _rivers(self):
        """Priority-flood from the coast: every land cell gets a downhill path to the sea,
        then rainfall is accumulated along those paths. Big accumulations are rivers."""
        W, H, land = self.W, self.H, self.land
        flat_land = land.ravel()
        filled = self.elev.ravel().copy()
        flow = np.full(W * H, -1, np.int64)
        visited = ~flat_land.copy()
        heap = []
        coast = land & (box_sum(~land, 1) > 0)
        coast = coast | land & ((self.gx == 0) | (self.gy == 0) | (self.gx == W - 1) | (self.gy == H - 1))
        for c in np.flatnonzero(coast.ravel()):
            visited[c] = True
            heap.append((filled[c], int(c)))
        heapq.heapify(heap)
        order = []
        while heap:
            h, c = heapq.heappop(heap)
            order.append(c)
            x, y = divmod(c, H)
            for dx, dy in NEIGH8:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H:
                    nc = nx * H + ny
                    if not visited[nc]:
                        visited[nc] = True
                        filled[nc] = max(filled[nc], h + 1e-6)
                        flow[nc] = c
                        heapq.heappush(heap, (filled[nc], nc))
        acc = (0.3 + self.moist.ravel()) * flat_land
        for c in reversed(order):
            d = flow[c]
            if d >= 0:
                acc[d] += acc[c]
        self.flow = flow
        self.acc = acc.reshape(W, H)
        thr = np.quantile(acc[flat_land], 0.92)
        self.river = (self.acc > thr) & land

    # ----------------------------------------------------------------- terrain
    def _terrain(self):
        land, e, m = self.land, self.elev, self.moist
        le = e[land]
        mtn, hill = np.quantile(le, 0.91), np.quantile(le, 0.72)
        t = np.full(land.shape, SEA, np.int8)
        t[land] = PLAINS
        t[land & (m > 0.62)] = FOREST
        t[land & (m < 0.22)] = DESERT
        t[land & (e >= hill)] = HILLS
        t[land & (e >= mtn)] = MOUNTAINS
        self.terrain = t
        base = np.array([0, 1.0, 0.55, 0.6, 0.12, 0.2])[t]
        fert = base * (0.55 + 0.6 * m)
        near_river = (box_sum(self.river, 1) > 0) & land & (t != MOUNTAINS)
        fert = np.where(near_river, fert + 0.35, fert)
        self.fertility = np.clip(fert, 0, 1.5) * land
        self.forest_cap = np.array([0, 0.15, 1.0, 0.5, 0.2, 0.05])[t] * land
        self.wood = self.forest_cap.copy()
        self.coast = land & (box_sum(~land, 1) > 0)

    # --------------------------------------------------------------- provinces
    def _provinces(self, rng):
        W, H, P = self.W, self.H, self.P
        land_cells = np.flatnonzero(self.land.ravel())
        n_p = max(8, round(len(land_cells) / P["cells_per_province"]))
        spacing = math.sqrt(len(land_cells) / n_p) * 0.8
        lx, ly = np.divmod(land_cells, H)
        seeds, tries = [], 0
        while len(seeds) < n_p and tries < 40000:
            i = rng.integers(len(land_cells))
            if all((lx[i] - sx) ** 2 + (ly[i] - sy) ** 2 >= spacing ** 2 for sx, sy in seeds):
                seeds.append((lx[i], ly[i]))
            tries += 1
        seed_cells = np.array([sx * H + sy for sx, sy in seeds])
        cost = CELL_COST[self.terrain.ravel()]
        cost = np.where(self.river.ravel(), cost * 1.6, cost)   # rivers tend to be borders
        G = grid_graph(W, H, cost, self.land.ravel())
        _, _, sources = dijkstra(G, indices=seed_cells, min_only=True, return_predecessors=True)
        lookup = {int(c): i for i, c in enumerate(seed_cells)}
        pm = np.array([lookup.get(int(s), -1) for s in sources], np.int32)
        # Land the flood couldn't reach (separate islands without a seed): nearest seed.
        missing = np.flatnonzero(self.land.ravel() & (pm < 0))
        if len(missing):
            mx, my = np.divmod(missing, H)
            sx = np.array([s[0] for s in seeds])
            sy = np.array([s[1] for s in seeds])
            d = (mx[:, None] - sx[None]) ** 2 + (my[:, None] - sy[None]) ** 2
            pm[missing] = d.argmin(1)
        pm[~self.land.ravel()] = -1
        self.prov_map = pm.reshape(W, H)
        self.n_prov = n = len(seeds)

        flat_fert = self.fertility.ravel()
        self.prov_cells = [np.flatnonzero(pm == i) for i in range(n)]
        self.prov_area = np.array([len(c) for c in self.prov_cells])
        self.prov_fert = np.array([flat_fert[c].sum() for c in self.prov_cells])
        river, coast = self.river.ravel(), self.coast.ravel()
        self.prov_coast = np.array([coast[c].any() for c in self.prov_cells])
        self.prov_river = np.array([river[c].any() for c in self.prov_cells])
        caps = []
        for i, cells in enumerate(self.prov_cells):
            score = flat_fert[cells] + 0.6 * river[cells] + 0.5 * coast[cells] + rng.random(len(cells)) * 0.2
            caps.append(int(cells[np.argmax(score)]))
        self.prov_capital = np.array(caps)
        self.prov_cx, self.prov_cy = np.divmod(self.prov_capital, H)
        # Adjacency between provinces.
        adj = [set() for _ in range(n)]
        for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            a = self.prov_map[max(0, -dx):W - max(0, dx), max(0, -dy):H - max(0, dy)]
            b = self.prov_map[max(0, dx):W - max(0, -dx), max(0, dy):H - max(0, -dy)]
            ok = (a >= 0) & (b >= 0) & (a != b)
            for u, v in set(zip(a[ok].tolist(), b[ok].tolist())):
                adj[u].add(v)
                adj[v].add(u)
        self.prov_adj = adj
        self.prov_names = []
        used = set()
        for i in range(n):
            k = 0
            while True:
                nm = names.place_name(self.seed, ("prov", i, k))
                if nm not in used:
                    break
                k += 1
            used.add(nm)
            self.prov_names.append(nm)

    # ---------------------------------------------------------------- deposits
    def _deposits(self, rng):
        P, t, land = self.P, self.terrain, self.land
        near_river = box_sum(self.river, 2) > 0
        eligible = {
            "iron": land & ((t == HILLS) | (t == MOUNTAINS) | (self.elev > 0.55)),
            "coal": land & ((t == PLAINS) | (t == HILLS) | (t == FOREST)),
            "gold": land & ((t == HILLS) | (t == MOUNTAINS)) & near_river,
        }
        # coalfields and ore fields big enough to be worked for generations; gold strikes play out fast
        amounts = {"iron": (4000, 25000), "coal": (10000, 60000), "gold": (40, 250)}
        scale = land.sum() / 3400
        cells, kinds, amt = [], [], []
        for k, name in enumerate(DEPOSIT_KINDS):
            noise = fbm(self.xs * 2.5, self.ys * 2.5, 3, offset=211.0 + 37 * k)
            noise = noise + rng.random(noise.shape) * 0.15
            elig = np.flatnonzero(eligible[name].ravel())
            if len(elig) == 0:
                continue
            want = max(2, int(round(P["deposit_count"][name] * scale)))
            order = elig[np.argsort(-noise.ravel()[elig])]
            chosen = []
            ex, ey = np.divmod(order, self.H)
            for c, x, y in zip(order, ex, ey):
                if all(max(abs(x - a), abs(y - b)) >= 3 for a, b in chosen):
                    chosen.append((x, y))
                    if len(chosen) >= want:
                        break
            sel = np.array([x * self.H + y for x, y in chosen])
            lo, hi = amounts[name]
            cells.append(sel)
            kinds.append(np.full(len(sel), k, np.int8))
            amt.append(lo + (hi - lo) * rng.random(len(sel)) ** 1.5)
        self.dep_cell = np.concatenate(cells)
        self.dep_kind = np.concatenate(kinds)
        self.dep_amount = np.concatenate(amt)
        self.dep_init = self.dep_amount.copy()
        lo_hi = np.array([amounts[DEPOSIT_KINDS[k]] for k in self.dep_kind], float)
        self.dep_rich = self.dep_init > lo_hi[:, 0] + 0.6 * (lo_hi[:, 1] - lo_hi[:, 0])
        self.dep_x, self.dep_y = np.divmod(self.dep_cell, self.H)
        self.dep_prov = self.prov_map.ravel()[self.dep_cell]
        tt = t.ravel()[self.dep_cell]
        self.dep_diff = np.where(tt == MOUNTAINS, 1.7, np.where(tt == HILLS, 1.2, 1.0))
        self.dep_vis = rng.random(len(self.dep_cell))
        self.dep_known = self.dep_vis > 1 - P["visible_at_start"]
        self.dep_public = self.dep_known.copy()
        self.dep_finder = np.full(len(self.dep_cell), -1, np.int32)
        self.dep_found_year = np.where(self.dep_known, P["start_year"], -1)
        self.dep_mine = np.full(len(self.dep_cell), -1, np.int32)    # firm working it
        self.cell_dep = np.full(self.W * self.H, -1, np.int32)
        self.cell_dep[self.dep_cell] = np.arange(len(self.dep_cell))

    # --------------------------------------------------------------- ley sites
    def _ley(self, rng):
        t = self.terrain.ravel()
        ok = np.flatnonzero(self.land.ravel() & (t != MOUNTAINS) & (t != SEA))
        weight = np.where(np.isin(t[ok], [HILLS, FOREST]), 3.0, 1.0)
        weight /= weight.sum()
        sites, tries = [], 0
        while len(sites) < self.P["ley_sites"] and tries < 5000:
            c = int(rng.choice(ok, p=weight))
            x, y = divmod(c, self.H)
            if all(max(abs(x - a), abs(y - b)) >= 10 for a, b in sites):
                sites.append((x, y))
            tries += 1
        self.ley_sites = sites
        self.ley = np.zeros((self.W, self.H))
        for x, y in sites:
            d = np.maximum(np.abs(self.gx - x), np.abs(self.gy - y))
            self.ley = np.maximum(self.ley, np.clip(1 - d / 5, 0, None))

    # --------------------------------------------------------------- transport
    def update_transport(self):
        """Cheapest shipping cost between every pair of province capitals.
        Rivers and sea lanes are far cheaper than overland, as before railways."""
        t = self.terrain.ravel()
        pm = self.prov_map.ravel()
        land_cost = CELL_COST[t] / self.land_lever
        p_ok = np.clip(pm, 0, None)
        road = np.maximum(self.road, self.works)
        land_cost = land_cost * (1 - 0.35 * road[p_ok]) * np.where(self.rail[p_ok], 0.3, 1.0)
        water = RIVER_COST / self.water_lever
        cost = np.where(self.river.ravel(), np.minimum(land_cost, water), land_cost)
        cost = np.where(t == SEA, CELL_COST[SEA] / self.water_lever, cost)
        G = grid_graph(self.W, self.H, cost, np.ones(self.W * self.H, bool))
        D = dijkstra(G, indices=self.prov_capital)
        self.T = D[:, self.prov_capital]
        np.fill_diagonal(self.T, 0.0)
