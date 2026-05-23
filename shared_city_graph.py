from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, List, Optional, Set, Tuple


Position = Tuple[int, int]
GraphListener = Callable[[dict], None]


@dataclass
class CityNode:
    node_id: Position
    location_type: str = "Empty"
    population_density: float = 0.0
    risk_level: str = "Low"
    risk_multiplier: float = 1.0
    accessible: bool = True
    cluster_id: int = 0
    incident_rate: float = 0.0


@dataclass
class CityEdge:
    u: Position
    v: Position
    base_cost: float
    risk_multiplier: float = 1.0
    passable: bool = True
    effective_cost: float = 1.0

    def key(self) -> frozenset[Position]:
        return frozenset((self.u, self.v))

    def recompute_effective_cost(self) -> None:
        if not self.passable:
            self.effective_cost = math.inf
        else:
            self.effective_cost = self.base_cost * self.risk_multiplier


class SharedCityGraph:
    """
    Single-source-of-truth city graph for all challenges.
    """

    RISK_TO_MULTIPLIER: Dict[str, float] = {"Low": 1.0, "Medium": 1.3, "High": 1.8}
    DENSITY_RANGES: Dict[str, Tuple[float, float]] = {
        "Residential": (60.0, 100.0),
        "Industrial": (40.0, 70.0),
        "School": (20.0, 50.0),
        "Hospital": (20.0, 50.0),
        "Power Plant": (10.0, 30.0),
        "Ambulance Depot": (10.0, 30.0),
        "Empty": (0.0, 0.0),
    }

    def __init__(self, rows: int, cols: int, seed: int = 42, edge_risk_policy: str = "average") -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive.")
        self.rows = rows
        self.cols = cols
        self.rng = random.Random(seed)
        self.edge_risk_policy = edge_risk_policy  # "average", "destination", or "max"

        self.nodes: Dict[Position, CityNode] = {
            (r, c): CityNode(node_id=(r, c))
            for r in range(rows)
            for c in range(cols)
        }
        self.edges: Dict[frozenset[Position], CityEdge] = {}
        self._listeners: List[GraphListener] = []
        self._build_default_grid_edges()
        self._validate_edge_risk_policy()

    # ---------------------------
    # Graph initialization helpers
    # ---------------------------
    def _in_bounds(self, p: Position) -> bool:
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    def _grid_neighbors(self, p: Position) -> List[Position]:
        r, c = p
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [x for x in candidates if self._in_bounds(x)]

    def _build_default_grid_edges(self) -> None:
        seen: Set[frozenset[Position]] = set()
        for p in self.nodes:
            for q in self._grid_neighbors(p):
                k = frozenset((p, q))
                if k in seen:
                    continue
                seen.add(k)
                base = self._compute_base_cost(p, q)
                edge = CityEdge(u=p, v=q, base_cost=base, risk_multiplier=1.0, passable=True, effective_cost=base)
                self.edges[k] = edge

    def _validate_edge_risk_policy(self) -> None:
        if self.edge_risk_policy not in {"average", "destination", "max"}:
            raise ValueError("edge_risk_policy must be one of: average, destination, max")

    # ---------------------------
    # Event system
    # ---------------------------
    def subscribe(self, listener: GraphListener) -> None:
        self._listeners.append(listener)

    def _emit(self, event_type: str, step: Optional[int], detail: dict) -> None:
        payload = {"step": step, "event_type": event_type, "detail": detail}
        for listener in self._listeners:
            listener(payload)

    # ---------------------------
    # Required API methods
    # ---------------------------
    def get_node(self, node_id: Position) -> CityNode:
        return self.nodes[node_id]

    def get_edge(self, u: Position, v: Position) -> Optional[CityEdge]:
        return self.edges.get(frozenset((u, v)))

    def get_all_neighbors(self, node_id: Position, passable_only: bool = True) -> List[Position]:
        out: List[Position] = []
        for n in self._grid_neighbors(node_id):
            e = self.get_edge(node_id, n)
            if e is None:
                continue
            if passable_only and not e.passable:
                continue
            if passable_only and not self.nodes[n].accessible:
                continue
            out.append(n)
        return out

    # ---------------------------
    # Challenge-2 road network controls
    # ---------------------------
    def disable_all_roads(self, step: Optional[int] = None) -> None:
        for edge in self.edges.values():
            edge.passable = False
            edge.recompute_effective_cost()
        for p in self.nodes:
            self.recompute_accessibility(p, step=step)
        self._emit("road_network_reset", step, {"passable_roads": 0})

    def load_road_network(self, road_edges: List[Tuple[Position, Position]], step: Optional[int] = None) -> None:
        """
        Activates only the provided roads and deactivates others.
        Intended to apply Challenge-2 optimized network on top of full grid candidates.
        """
        selected = {frozenset((u, v)) for (u, v) in road_edges}
        for key, edge in self.edges.items():
            edge.passable = key in selected
            edge.base_cost = self._compute_base_cost(edge.u, edge.v)
            edge.risk_multiplier = self._edge_risk_multiplier(edge.u, edge.v)
            edge.recompute_effective_cost()
        for p in self.nodes:
            self.recompute_accessibility(p, step=step)
        self._emit(
            "road_network_loaded",
            step,
            {"selected_roads": len(selected), "total_candidate_roads": len(self.edges)},
        )

    # ---------------------------
    # Node updates
    # ---------------------------
    def set_location_type(self, node_id: Position, location_type: str, auto_density: bool = True, step: Optional[int] = None) -> None:
        node = self.nodes[node_id]
        node.location_type = location_type
        if auto_density:
            lo, hi = self.DENSITY_RANGES.get(location_type, (0.0, 0.0))
            node.population_density = self.rng.uniform(lo, hi) if hi > lo else 0.0

        # Recompute base/effective costs for incident edges because residential affects base cost.
        for n in self._grid_neighbors(node_id):
            edge = self.get_edge(node_id, n)
            if edge is None:
                continue
            edge.base_cost = self._compute_base_cost(edge.u, edge.v)
            edge.risk_multiplier = self._edge_risk_multiplier(edge.u, edge.v)
            edge.recompute_effective_cost()

        self._emit(
            "location_type_updated",
            step,
            {"node_id": node_id, "location_type": location_type, "population_density": node.population_density},
        )

    def set_population_density(self, node_id: Position, value: float, step: Optional[int] = None) -> None:
        self.nodes[node_id].population_density = float(value)
        self._emit("population_density_updated", step, {"node_id": node_id, "population_density": value})

    def set_cluster_id(self, node_id: Position, cluster_id: int, step: Optional[int] = None) -> None:
        self.nodes[node_id].cluster_id = int(cluster_id)
        self._emit("cluster_updated", step, {"node_id": node_id, "cluster_id": int(cluster_id)})

    def set_incident_rate(self, node_id: Position, incident_rate: float, step: Optional[int] = None) -> None:
        self.nodes[node_id].incident_rate = float(incident_rate)
        self._emit("incident_rate_updated", step, {"node_id": node_id, "incident_rate": float(incident_rate)})

    # ---------------------------
    # Risk and cost propagation
    # ---------------------------
    def update_risk_index(self, node_id: Position, risk_level: str, step: Optional[int] = None) -> None:
        if risk_level not in self.RISK_TO_MULTIPLIER:
            raise ValueError(f"Unsupported risk level: {risk_level}")
        node = self.nodes[node_id]
        node.risk_level = risk_level
        node.risk_multiplier = self.RISK_TO_MULTIPLIER[risk_level]

        # As per design, adjacent edges should immediately reflect risk update.
        for n in self._grid_neighbors(node_id):
            edge = self.get_edge(node_id, n)
            if edge is None:
                continue
            edge.risk_multiplier = self._edge_risk_multiplier(edge.u, edge.v)
            edge.recompute_effective_cost()

        self._emit(
            "risk_updated",
            step,
            {
                "node_id": node_id,
                "risk_level": risk_level,
                "risk_multiplier": node.risk_multiplier,
            },
        )

    # ---------------------------
    # Road passability and accessibility
    # ---------------------------
    def mark_road_flooded(self, u: Position, v: Position, step: Optional[int] = None) -> None:
        self.set_road_passable(u, v, passable=False, step=step)

    def set_road_passable(self, u: Position, v: Position, passable: bool, step: Optional[int] = None) -> None:
        edge = self.get_edge(u, v)
        if edge is None:
            raise ValueError(f"Road does not exist between {u} and {v}")
        edge.passable = bool(passable)
        edge.recompute_effective_cost()

        self.recompute_accessibility(u, step=step)
        self.recompute_accessibility(v, step=step)

        self._emit(
            "road_passability_changed",
            step,
            {
                "u": u,
                "v": v,
                "passable": passable,
                "effective_cost": edge.effective_cost,
            },
        )

    def recompute_accessibility(self, node_id: Position, step: Optional[int] = None) -> None:
        old = self.nodes[node_id].accessible
        incident_passable = False
        for n in self._grid_neighbors(node_id):
            edge = self.get_edge(node_id, n)
            if edge and edge.passable:
                incident_passable = True
                break
        self.nodes[node_id].accessible = incident_passable if self._grid_neighbors(node_id) else True
        if self.nodes[node_id].accessible != old:
            self._emit(
                "accessibility_changed",
                step,
                {"node_id": node_id, "accessible": self.nodes[node_id].accessible},
            )

    # ---------------------------
    # Internals
    # ---------------------------
    def _compute_base_cost(self, u: Position, v: Position) -> float:
        lu = self.nodes[u].location_type
        lv = self.nodes[v].location_type
        return 0.8 if ("Residential" in (lu, lv)) else 1.0

    def _edge_risk_multiplier(self, u: Position, v: Position) -> float:
        ru = self.nodes[u].risk_multiplier
        rv = self.nodes[v].risk_multiplier
        if self.edge_risk_policy == "average":
            return (ru + rv) / 2.0
        if self.edge_risk_policy == "max":
            return max(ru, rv)
        # "destination": for undirected edge representation use conservative endpoint max.
        return max(ru, rv)


def _demo() -> None:
    graph = SharedCityGraph(rows=6, cols=6, seed=7)
    logs: List[dict] = []
    graph.subscribe(lambda e: logs.append(e))

    graph.set_location_type((2, 2), "Residential", step=0)
    graph.set_location_type((2, 3), "Hospital", step=0)
    graph.update_risk_index((2, 2), "High", step=1)
    graph.mark_road_flooded((2, 2), (2, 3), step=2)

    edge = graph.get_edge((2, 2), (2, 3))
    print("SharedCityGraph demo")
    print("Edge passable:", edge.passable if edge else None)
    print("Edge effective cost:", edge.effective_cost if edge else None)
    print("Node (2,2) accessible:", graph.get_node((2, 2)).accessible)
    print("Events emitted:", len(logs))


if __name__ == "__main__":
    _demo()
