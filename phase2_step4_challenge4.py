from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple


Position = Tuple[int, int]
RoadListener = Callable[[Position, Position, bool], None]


@dataclass
class NodeState:
    accessible: bool = True
    risk_multiplier: float = 1.0
    location_type: str = "Empty"


class DynamicCityGraph:
    """
    Shared graph for dynamic routing.
    Supports edge passability updates + observer callbacks.
    """

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.nodes: Dict[Position, NodeState] = {
            (r, c): NodeState() for r in range(rows) for c in range(cols)
        }
        self.blocked_edges: Set[frozenset[Position]] = set()
        self.listeners: List[RoadListener] = []

    def in_bounds(self, p: Position) -> bool:
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    def neighbors(self, p: Position) -> List[Position]:
        r, c = p
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        out: List[Position] = []
        for x in candidates:
            if not self.in_bounds(x):
                continue
            if frozenset((p, x)) in self.blocked_edges:
                continue
            if not self.nodes[x].accessible:
                continue
            out.append(x)
        return out

    def edge_cost(self, a: Position, b: Position) -> float:
        base = 0.8 if (self.nodes[a].location_type == "Residential" or self.nodes[b].location_type == "Residential") else 1.0
        return base * self.nodes[b].risk_multiplier

    def subscribe_road_events(self, listener: RoadListener) -> None:
        self.listeners.append(listener)

    def set_road_passable(self, a: Position, b: Position, passable: bool) -> None:
        key = frozenset((a, b))
        if passable:
            self.blocked_edges.discard(key)
        else:
            self.blocked_edges.add(key)
        self._recompute_accessibility(a)
        self._recompute_accessibility(b)
        for listener in self.listeners:
            listener(a, b, passable)

    def _recompute_accessibility(self, p: Position) -> None:
        # Accessible iff at least one incident road is passable (or no neighbors in tiny edge case).
        r, c = p
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        valid = [x for x in candidates if self.in_bounds(x)]
        if not valid:
            self.nodes[p].accessible = True
            return
        self.nodes[p].accessible = any(frozenset((p, n)) not in self.blocked_edges for n in valid)


class EmergencyRouter:
    """
    Challenge 4:
    - Visit civilians in given order (no skipping)
    - Use Dijkstra for optimal shortest currently-available path
    - Re-route immediately on road passability changes
    """

    def __init__(self, graph: DynamicCityGraph) -> None:
        self.graph = graph
        self.current_position: Optional[Position] = None
        self.current_destination: Optional[Position] = None
        self.current_path: List[Position] = []
        self.path_index = 0
        self.reroute_required = False
        self.event_log: List[str] = []
        self.graph.subscribe_road_events(self._on_road_update)

    def _on_road_update(self, a: Position, b: Position, passable: bool) -> None:
        if passable:
            return
        if not self.current_path:
            return
        changed = frozenset((a, b))
        used_edges = {frozenset((self.current_path[i], self.current_path[i + 1])) for i in range(len(self.current_path) - 1)}
        if changed in used_edges:
            self.reroute_required = True
            self.event_log.append(f"Road blocked on active route: {a}<->{b}. Immediate reroute flagged.")
            # Strict immediate response: reroute at event time, not delayed to next tick.
            self._reroute()

    def _dijkstra(self, src: Position, dst: Position) -> List[Position]:
        dist: Dict[Position, float] = {src: 0.0}
        parent: Dict[Position, Optional[Position]] = {src: None}
        pq: List[Tuple[float, Position]] = [(0.0, src)]
        while pq:
            cur_d, u = heapq.heappop(pq)
            if cur_d > dist.get(u, float("inf")):
                continue
            if u == dst:
                break
            for v in self.graph.neighbors(u):
                nd = cur_d + self.graph.edge_cost(u, v)
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))
        if dst not in parent:
            return []
        path: List[Position] = []
        cur: Optional[Position] = dst
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def begin_mission(self, start: Position, destination: Position) -> bool:
        """Public entry: set start and destination, build the initial Dijkstra path."""
        self.current_position = start
        self.current_destination = destination
        self.path_index = 0
        self.reroute_required = False
        if not self.graph.nodes[destination].accessible:
            self.event_log.append(f"Destination {destination} inaccessible at mission start.")
            self.current_path = []
            return False
        self.current_path = self._dijkstra(start, destination)
        if not self.current_path:
            self.event_log.append(f"No path from {start} to {destination} at mission start.")
            return False
        self.event_log.append(f"Mission begin: {start} -> {destination}, hops={len(self.current_path) - 1}.")
        return True

    def advance_one_hop(self) -> Optional[Position]:
        """Take exactly one edge along the current best path. Returns new position, or None on failure."""
        if self.current_position is None or self.current_destination is None:
            return None
        if self.reroute_required:
            if not self._reroute():
                return None
        if self.path_index + 1 >= len(self.current_path):
            if not self._reroute():
                return None
        next_pos = self.current_path[self.path_index + 1]
        if frozenset((self.current_position, next_pos)) in self.graph.blocked_edges:
            self.reroute_required = True
            if not self._reroute():
                return None
            if self.path_index + 1 >= len(self.current_path):
                return None
            next_pos = self.current_path[self.path_index + 1]
        self.current_position = next_pos
        self.path_index += 1
        return next_pos

    def _reroute(self) -> bool:
        if self.current_position is None or self.current_destination is None:
            return False
        if not self.graph.nodes[self.current_destination].accessible:
            self.event_log.append(f"Destination {self.current_destination} inaccessible. Mission paused.")
            return False
        new_path = self._dijkstra(self.current_position, self.current_destination)
        if not new_path:
            self.event_log.append(f"No available path from {self.current_position} to {self.current_destination}.")
            return False
        self.current_path = new_path
        self.path_index = 0
        self.reroute_required = False
        self.event_log.append(f"Rerouted: {self.current_position} -> {self.current_destination}, hops={len(new_path)-1}.")
        return True

    def run_mission(self, start: Position, civilians_in_order: List[Position], dynamic_events: Dict[int, List[Tuple[Position, Position, bool]]]) -> bool:
        """
        dynamic_events: step -> list of (u, v, passable)
        Step counter increments after each movement action.
        """
        if not civilians_in_order:
            return True
        self.current_position = start
        step = 0
        self.event_log.append(f"Mission start at {start}. Civilians to visit (ordered): {civilians_in_order}")

        for idx, destination in enumerate(civilians_in_order, start=1):
            self.current_destination = destination
            if not self.graph.nodes[destination].accessible:
                self.event_log.append(f"Civilian {idx} at {destination} is inaccessible. Mission failed.")
                return False

            self.current_path = self._dijkstra(self.current_position, destination)
            self.path_index = 0
            if not self.current_path:
                self.event_log.append(f"No path to civilian {idx} at {destination}. Mission failed.")
                return False
            self.event_log.append(f"Heading to civilian {idx}/{len(civilians_in_order)} at {destination}, initial hops={len(self.current_path)-1}.")

            while self.current_position != destination:
                # Apply live environment changes at this simulation step.
                for (u, v, passable) in dynamic_events.get(step, []):
                    self.graph.set_road_passable(u, v, passable)
                    status = "open" if passable else "blocked"
                    self.event_log.append(f"[step {step}] Road {u}<->{v} changed: {status}.")

                if self.reroute_required:
                    if not self._reroute():
                        return False

                # Move one edge along the current best path.
                if self.path_index + 1 >= len(self.current_path):
                    if not self._reroute():
                        return False
                next_pos = self.current_path[self.path_index + 1]
                if frozenset((self.current_position, next_pos)) in self.graph.blocked_edges:
                    self.reroute_required = True
                    if not self._reroute():
                        return False
                    continue
                self.current_position = next_pos
                self.path_index += 1
                step += 1

            self.event_log.append(f"Reached civilian {idx}/{len(civilians_in_order)} at {destination}.")

        self.event_log.append("Mission complete. All civilians reached in required sequence.")
        return True


def demo_step4() -> None:
    graph = DynamicCityGraph(rows=10, cols=10)

    # Add some residential zones for 0.8 base road behavior.
    for p in [(2, 2), (2, 3), (2, 4), (7, 6), (7, 7)]:
        graph.nodes[p].location_type = "Residential"

    # Add risk multipliers from challenge-5 style integration.
    for p in [(5, 5), (5, 6), (6, 6)]:
        graph.nodes[p].risk_multiplier = 1.8
    for p in [(3, 5), (4, 5), (6, 5)]:
        graph.nodes[p].risk_multiplier = 1.3

    router = EmergencyRouter(graph)
    start = (0, 0)
    civilians_in_order = [(2, 7), (8, 8), (9, 2)]  # strict sequence, no skipping

    # Simulate flooding while in transit.
    dynamic_events = {
        3: [((1, 3), (1, 4), False)],
        6: [((4, 7), (5, 7), False)],
        10: [((7, 8), (8, 8), False)],  # may force reroute near destination
    }

    ok = router.run_mission(start=start, civilians_in_order=civilians_in_order, dynamic_events=dynamic_events)
    print("Step 4 (Challenge 4) success:", ok)
    print("Event log:")
    for line in router.event_log:
        print("-", line)


if __name__ == "__main__":
    demo_step4()
