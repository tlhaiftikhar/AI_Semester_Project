from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple


Position = Tuple[int, int]


@dataclass(frozen=True)
class Edge:
    u: Position
    v: Position
    cost: float

    def key(self) -> frozenset[Position]:
        return frozenset((self.u, self.v))


class UnionFind:
    def __init__(self, vertices: List[Position]) -> None:
        self.parent: Dict[Position, Position] = {v: v for v in vertices}
        self.rank: Dict[Position, int] = {v: 0 for v in vertices}

    def find(self, x: Position) -> Position:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: Position, b: Position) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1
        return True


class CityRoadOptimizer:
    """
    Challenge 2 implementation aligned with project + phase 1 design:
      1) Build minimum-cost connected network using Kruskal MST
      2) Ensure hospital->depot path has no bridge edge by adding minimum-cost
         non-tree edges that cover critical bridges.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        location_types: Dict[Position, str],
        primary_hospital: Position,
        ambulance_depot: Position,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.location_types = location_types
        self.primary_hospital = primary_hospital
        self.ambulance_depot = ambulance_depot
        self.vertices = [(r, c) for r in range(rows) for c in range(cols)]
        self.all_edges = self._build_candidate_edges()

    def _in_bounds(self, p: Position) -> bool:
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    def _neighbors_4(self, p: Position) -> List[Position]:
        r, c = p
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [x for x in candidates if self._in_bounds(x)]

    def _road_cost(self, a: Position, b: Position) -> float:
        # Project spec: roads through residential zones cost 0.8, else 1.0.
        ta = self.location_types.get(a, "Empty")
        tb = self.location_types.get(b, "Empty")
        return 0.8 if ta == "Residential" or tb == "Residential" else 1.0

    def _build_candidate_edges(self) -> List[Edge]:
        edges: List[Edge] = []
        seen: Set[frozenset[Position]] = set()
        for u in self.vertices:
            for v in self._neighbors_4(u):
                key = frozenset((u, v))
                if key in seen:
                    continue
                seen.add(key)
                edges.append(Edge(u=u, v=v, cost=self._road_cost(u, v)))
        return edges

    def kruskal_mst(self) -> List[Edge]:
        uf = UnionFind(self.vertices)
        mst: List[Edge] = []
        for e in sorted(self.all_edges, key=lambda x: x.cost):
            if uf.union(e.u, e.v):
                mst.append(e)
                if len(mst) == len(self.vertices) - 1:
                    break
        return mst

    @staticmethod
    def _adjacency(edges: List[Edge]) -> Dict[Position, List[Tuple[Position, Edge]]]:
        adj: Dict[Position, List[Tuple[Position, Edge]]] = {}
        for e in edges:
            adj.setdefault(e.u, []).append((e.v, e))
            adj.setdefault(e.v, []).append((e.u, e))
        return adj

    def find_bridges(self, edges: List[Edge]) -> Set[frozenset[Position]]:
        adj = self._adjacency(edges)
        timer = 0
        tin: Dict[Position, int] = {}
        low: Dict[Position, int] = {}
        visited: Set[Position] = set()
        bridges: Set[frozenset[Position]] = set()

        def dfs(v: Position, parent: Optional[Position]) -> None:
            nonlocal timer
            visited.add(v)
            tin[v] = low[v] = timer
            timer += 1
            for to, _edge in adj.get(v, []):
                if to == parent:
                    continue
                if to in visited:
                    low[v] = min(low[v], tin[to])
                else:
                    dfs(to, v)
                    low[v] = min(low[v], low[to])
                    if low[to] > tin[v]:
                        bridges.add(frozenset((v, to)))

        for v in self.vertices:
            if v not in visited and v in adj:
                dfs(v, None)
        return bridges

    def find_tree_path(self, edges: List[Edge], src: Position, dst: Position) -> List[Position]:
        adj = self._adjacency(edges)
        parent: Dict[Position, Optional[Position]] = {src: None}
        q: List[Position] = [src]
        head = 0
        while head < len(q):
            cur = q[head]
            head += 1
            if cur == dst:
                break
            for nxt, _e in adj.get(cur, []):
                if nxt in parent:
                    continue
                parent[nxt] = cur
                q.append(nxt)
        if dst not in parent:
            return []
        path: List[Position] = []
        cur: Optional[Position] = dst
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    @staticmethod
    def _path_edges(path: List[Position]) -> Set[frozenset[Position]]:
        out: Set[frozenset[Position]] = set()
        for i in range(len(path) - 1):
            out.add(frozenset((path[i], path[i + 1])))
        return out

    def _tree_path_between(self, tree_edges: List[Edge], a: Position, b: Position) -> List[Position]:
        return self.find_tree_path(tree_edges, a, b)

    def _build_lca(
        self,
        tree_edges: List[Edge],
        root: Position,
    ) -> Tuple[Dict[Position, int], Dict[Position, List[Position]], Dict[Position, Optional[Position]]]:
        """
        Build binary-lifting LCA tables on the MST tree.
        """
        adj = self._adjacency(tree_edges)
        n = len(self.vertices)
        lg = max(1, math.ceil(math.log2(max(2, n))))

        depth: Dict[Position, int] = {v: -1 for v in self.vertices}
        parent: Dict[Position, Optional[Position]] = {v: None for v in self.vertices}
        up: Dict[Position, List[Position]] = {v: [root] * (lg + 1) for v in self.vertices}

        stack: List[Position] = [root]
        depth[root] = 0
        parent[root] = root
        up[root][0] = root
        for j in range(1, lg + 1):
            up[root][j] = root

        while stack:
            v = stack.pop()
            for to, _e in adj.get(v, []):
                if depth[to] != -1:
                    continue
                depth[to] = depth[v] + 1
                parent[to] = v
                up[to][0] = v
                for j in range(1, lg + 1):
                    up[to][j] = up[up[to][j - 1]][j - 1]
                stack.append(to)

        return depth, up, parent

    def _lca(
        self,
        a: Position,
        b: Position,
        depth: Dict[Position, int],
        up: Dict[Position, List[Position]],
    ) -> Position:
        if depth[a] < depth[b]:
            a, b = b, a

        lg = len(up[a]) - 1
        diff = depth[a] - depth[b]
        for j in range(lg, -1, -1):
            if diff & (1 << j):
                a = up[a][j]

        if a == b:
            return a

        for j in range(lg, -1, -1):
            if up[a][j] != up[b][j]:
                a = up[a][j]
                b = up[b][j]

        return up[a][0]

    def _collect_path_edges_with_lca(
        self,
        a: Position,
        b: Position,
        depth: Dict[Position, int],
        up: Dict[Position, List[Position]],
        parent: Dict[Position, Optional[Position]],
    ) -> Set[frozenset[Position]]:
        """
        Return tree edges on MST path(a,b) using LCA decomposition.
        """
        c = self._lca(a, b, depth, up)
        edges: Set[frozenset[Position]] = set()

        cur = a
        while cur != c:
            par = parent[cur]
            if par is None:
                break
            edges.add(frozenset((cur, par)))
            cur = par

        cur = b
        while cur != c:
            par = parent[cur]
            if par is None:
                break
            edges.add(frozenset((cur, par)))
            cur = par

        return edges

    def optimize_network(self) -> Tuple[List[Edge], Dict[str, str]]:
        mst = self.kruskal_mst()
        selected_keys: Set[frozenset[Position]] = {e.key() for e in mst}
        network = mst[:]
        depth, up, parent = self._build_lca(mst, self.primary_hospital)

        hp_path = self.find_tree_path(network, self.primary_hospital, self.ambulance_depot)
        if not hp_path:
            return network, {"status": "failed", "reason": "Hospital and depot disconnected in MST."}

        bridges = self.find_bridges(network)
        hp_bridges = self._path_edges(hp_path).intersection(bridges)

        # For every critical bridge in hospital->depot tree path,
        # choose minimum-cost non-tree edge whose induced cycle covers that bridge.
        while hp_bridges:
            bridge = next(iter(hp_bridges))
            best_edge: Optional[Edge] = None
            best_cover_count = 0
            best_cost = float("inf")

            for e in self.all_edges:
                if e.key() in selected_keys:
                    continue
                cycle_tree_edges = self._collect_path_edges_with_lca(
                    e.u, e.v, depth, up, parent
                )
                covered = cycle_tree_edges.intersection(hp_bridges)
                if not covered:
                    continue

                # Prefer edge that covers more remaining critical bridges, tie by lower cost.
                if len(covered) > best_cover_count or (len(covered) == best_cover_count and e.cost < best_cost):
                    best_edge = e
                    best_cover_count = len(covered)
                    best_cost = e.cost

            if best_edge is None:
                return network, {
                    "status": "failed",
                    "reason": "No non-tree edge can protect remaining hospital-depot bridge(s).",
                }

            network.append(best_edge)
            selected_keys.add(best_edge.key())
            bridges = self.find_bridges(network)
            hp_path = self.find_tree_path(network, self.primary_hospital, self.ambulance_depot)
            hp_bridges = self._path_edges(hp_path).intersection(bridges)

        return network, {"status": "ok", "reason": "2-edge connectivity enforced for hospital-depot path."}


def demo_step2() -> None:
    rows, cols = 8, 8
    location_types: Dict[Position, str] = {(r, c): "Empty" for r in range(rows) for c in range(cols)}

    # Example layout labels used for road-cost calculation.
    residential_cells = {(3, 3), (3, 4), (4, 3), (4, 4), (2, 3), (5, 4)}
    for cell in residential_cells:
        location_types[cell] = "Residential"
    location_types[(1, 1)] = "Hospital"
    location_types[(6, 6)] = "Ambulance Depot"

    optimizer = CityRoadOptimizer(
        rows=rows,
        cols=cols,
        location_types=location_types,
        primary_hospital=(1, 1),
        ambulance_depot=(6, 6),
    )
    network, info = optimizer.optimize_network()

    print("Step 2 (Challenge 2) status:", info["status"])
    print("-", info["reason"])
    print("Total selected roads:", len(network))
    print("Total road cost:", round(sum(e.cost for e in network), 2))

    bridges = optimizer.find_bridges(network)
    hp_path = optimizer.find_tree_path(network, optimizer.primary_hospital, optimizer.ambulance_depot)
    hp_bridges = CityRoadOptimizer._path_edges(hp_path).intersection(bridges)
    print("Hospital->Depot path length:", len(hp_path) - 1 if hp_path else -1)
    print("Critical bridges on Hospital->Depot path:", len(hp_bridges))


if __name__ == "__main__":
    demo_step2()
