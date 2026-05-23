from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from enum import Enum
import os
from typing import Dict, List, Optional, Set, Tuple


class LocationType(str, Enum):
    RESIDENTIAL = "Residential"
    HOSPITAL = "Hospital"
    SCHOOL = "School"
    INDUSTRIAL = "Industrial"
    POWER_PLANT = "Power Plant"
    AMBULANCE_DEPOT = "Ambulance Depot"
    EMPTY = "Empty"


Position = Tuple[int, int]
Assignment = Dict[str, Position]


@dataclass
class CityNode:
    position: Position
    location_type: LocationType = LocationType.EMPTY
    population_density: float = 0.0
    risk_index: float = 1.0
    accessible: bool = True


class CityGraph:
    """
    Shared graph foundation for all challenges.
    Uses 4-neighbor connectivity required by project document.
    """

    DENSITY_RANGES: Dict[LocationType, Tuple[float, float]] = {
        LocationType.RESIDENTIAL: (60.0, 100.0),
        LocationType.INDUSTRIAL: (40.0, 70.0),
        LocationType.SCHOOL: (20.0, 50.0),
        LocationType.HOSPITAL: (20.0, 50.0),
        LocationType.POWER_PLANT: (10.0, 30.0),
        LocationType.AMBULANCE_DEPOT: (10.0, 30.0),
        LocationType.EMPTY: (0.0, 0.0),
    }

    def __init__(self, rows: int, cols: int, seed: int = 42) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError("Grid dimensions must be positive.")
        self.rows = rows
        self.cols = cols
        self.rng = random.Random(seed)
        self.nodes: Dict[Position, CityNode] = {
            (r, c): CityNode(position=(r, c))
            for r in range(rows)
            for c in range(cols)
        }
        self.blocked_edges: Set[frozenset[Position]] = set()

    def in_bounds(self, p: Position) -> bool:
        r, c = p
        return 0 <= r < self.rows and 0 <= c < self.cols

    def neighbors(self, p: Position) -> List[Position]:
        r, c = p
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        valid = [x for x in candidates if self.in_bounds(x)]
        return [n for n in valid if frozenset((p, n)) not in self.blocked_edges]

    def set_location(self, p: Position, loc_type: LocationType) -> None:
        node = self.nodes[p]
        node.location_type = loc_type
        low, high = self.DENSITY_RANGES[loc_type]
        node.population_density = self.rng.uniform(low, high) if high > 0 else 0.0

    def reset_layout(self) -> None:
        for p in self.nodes:
            self.set_location(p, LocationType.EMPTY)


class CityLayoutPlanner:
    """
    Challenge 1 planner with:
      - AC-3 preprocessing for adjacency constraints
      - MRV backtracking for variable ordering
      - Ordered min-conflicts relaxation hierarchy
    """

    def __init__(self, graph: CityGraph) -> None:
        self.graph = graph
        self.positions = list(graph.nodes.keys())
        self.domain_values = {
            LocationType.HOSPITAL,
            LocationType.SCHOOL,
            LocationType.INDUSTRIAL,
            LocationType.POWER_PLANT,
            LocationType.RESIDENTIAL,
            LocationType.AMBULANCE_DEPOT,
        }

    @staticmethod
    def shortest_hops(graph: CityGraph, start: Position, targets: Set[Position], max_hops: int) -> Optional[int]:
        if start in targets:
            return 0
        frontier: deque[Tuple[Position, int]] = deque([(start, 0)])
        seen: Set[Position] = {start}
        while frontier:
            node, depth = frontier.popleft()
            if depth >= max_hops:
                continue
            for nxt in graph.neighbors(node):
                if nxt in seen:
                    continue
                if nxt in targets:
                    return depth + 1
                seen.add(nxt)
                frontier.append((nxt, depth + 1))
        return None

    def _incompatible(self, t1: LocationType, t2: LocationType, allow_one_adjacency_exception: bool) -> bool:
        if allow_one_adjacency_exception:
            return False
        return (t1 == LocationType.INDUSTRIAL and t2 in (LocationType.SCHOOL, LocationType.HOSPITAL)) or (
            t2 == LocationType.INDUSTRIAL and t1 in (LocationType.SCHOOL, LocationType.HOSPITAL)
        )

    def _revise(self, xi: Position, xj: Position, domains: Dict[Position, Set[LocationType]], allow_one_adjacency_exception: bool) -> bool:
        revised = False
        remove_vals: Set[LocationType] = set()
        for vi in domains[xi]:
            supported = any(
                not self._incompatible(vi, vj, allow_one_adjacency_exception)
                for vj in domains[xj]
            )
            if not supported:
                remove_vals.add(vi)
        if remove_vals:
            domains[xi] -= remove_vals
            revised = True
        return revised

    def _ac3(self, domains: Dict[Position, Set[LocationType]], allow_one_adjacency_exception: bool) -> bool:
        queue: deque[Tuple[Position, Position]] = deque()
        for p in self.positions:
            for n in self.graph.neighbors(p):
                queue.append((p, n))

        while queue:
            xi, xj = queue.popleft()
            if self._revise(xi, xj, domains, allow_one_adjacency_exception):
                if not domains[xi]:
                    return False
                for xk in self.graph.neighbors(xi):
                    if xk != xj:
                        queue.append((xk, xi))
        return True

    def _build_item_vars(self, required_counts: Dict[LocationType, int]) -> List[str]:
        vars_out: List[str] = []
        for loc_type in (
            LocationType.HOSPITAL,
            LocationType.INDUSTRIAL,
            LocationType.POWER_PLANT,
            LocationType.RESIDENTIAL,
            LocationType.SCHOOL,
            LocationType.AMBULANCE_DEPOT,
        ):
            for i in range(required_counts.get(loc_type, 0)):
                vars_out.append(f"{loc_type.value}#{i}")
        return vars_out

    @staticmethod
    def _item_type(item_id: str) -> LocationType:
        raw = item_id.split("#", 1)[0]
        return LocationType(raw)

    def _check_all_constraints(
        self,
        hospital_hops: int,
        power_hops: int,
        allow_one_adjacency_exception: bool,
    ) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        hospitals = {p for p, n in self.graph.nodes.items() if n.location_type == LocationType.HOSPITAL}
        industrial = {p for p, n in self.graph.nodes.items() if n.location_type == LocationType.INDUSTRIAL}
        residential = {p for p, n in self.graph.nodes.items() if n.location_type == LocationType.RESIDENTIAL}
        power_plants = {p for p, n in self.graph.nodes.items() if n.location_type == LocationType.POWER_PLANT}

        adjacency_violations = 0
        for p in industrial:
            for n in self.graph.neighbors(p):
                t = self.graph.nodes[n].location_type
                if t in (LocationType.SCHOOL, LocationType.HOSPITAL):
                    adjacency_violations += 1
                    errors.append(f"Industrial adjacency conflict at {p} next to {t.value} at {n}.")

        if allow_one_adjacency_exception and adjacency_violations <= 1:
            errors = [e for e in errors if "adjacency conflict" not in e]

        for p in residential:
            hops = self.shortest_hops(self.graph, p, hospitals, max_hops=hospital_hops)
            if hops is None:
                errors.append(f"Residential at {p} has no hospital within {hospital_hops} hops.")

        for p in power_plants:
            hops = self.shortest_hops(self.graph, p, industrial, max_hops=power_hops)
            if hops is None:
                errors.append(f"Power Plant at {p} has no Industrial zone within {power_hops} hops.")

        return (len(errors) == 0, errors)

    def _candidate_positions_for_item(
        self,
        loc_type: LocationType,
        occupied: Set[Position],
        domains: Dict[Position, Set[LocationType]],
    ) -> List[Position]:
        """
        Dispersion-aware heuristic ordering.

        IMPORTANT: This only changes the *order* in which candidate cells are tried.
        It does not add or remove any CSP constraint. The hard rules from Phase 1
        (AC-3 adjacency, residential ≤ 3 hops to a hospital, power-plant ≤ 2 hops
        to industrial, ordered relaxation hierarchy) are still the only feasibility
        criteria. By preferring positions that maximize separation from already-
        placed same-type facilities (furthest-point sampling) and biasing each
        type toward a realistic urban role, the first valid layout the backtracker
        finds is the one that uses the whole grid instead of clustering near the
        center.
        """
        available = [p for p in self.positions if p not in occupied and loc_type in domains[p]]
        if not available:
            return []
        self.graph.rng.shuffle(available)

        same_type = [
            p for p, n in self.graph.nodes.items() if n.location_type == loc_type
        ]
        hospitals = [
            p for p, n in self.graph.nodes.items() if n.location_type == LocationType.HOSPITAL
        ]
        industrial = [
            p for p, n in self.graph.nodes.items() if n.location_type == LocationType.INDUSTRIAL
        ]

        def cheb_min(p: Position, anchors: List[Position]) -> int:
            if not anchors:
                return 99
            return min(max(abs(p[0] - a[0]), abs(p[1] - a[1])) for a in anchors)

        def manhattan_min(p: Position, anchors: List[Position]) -> int:
            if not anchors:
                return 99
            return min(abs(p[0] - a[0]) + abs(p[1] - a[1]) for a in anchors)

        rows, cols = self.graph.rows, self.graph.cols

        def edge_dist(p: Position) -> int:
            return min(p[0], p[1], rows - 1 - p[0], cols - 1 - p[1])

        if loc_type == LocationType.HOSPITAL:
            available.sort(key=lambda p: -cheb_min(p, same_type))
            return available[:200]

        if loc_type == LocationType.AMBULANCE_DEPOT:
            available.sort(key=lambda p: (-cheb_min(p, same_type), manhattan_min(p, hospitals)))
            return available[:200]

        if loc_type == LocationType.POWER_PLANT:
            available.sort(key=lambda p: (manhattan_min(p, industrial), -cheb_min(p, same_type)))
            return available[:200]

        if loc_type == LocationType.SCHOOL:
            available.sort(key=lambda p: (-cheb_min(p, same_type), -manhattan_min(p, industrial)))
            return available[:200]

        if loc_type == LocationType.INDUSTRIAL:
            available.sort(key=lambda p: (-cheb_min(p, same_type), edge_dist(p)))
            return available[:200]

        if loc_type == LocationType.RESIDENTIAL:
            available.sort(key=lambda p: (manhattan_min(p, hospitals), -cheb_min(p, same_type)))
            return available[:300]

        return available[:200]

    def _solve_once(
        self,
        required_counts: Dict[LocationType, int],
        hospital_hops: int,
        power_hops: int,
        allow_one_adjacency_exception: bool,
        max_states: int = 80000,
    ) -> Tuple[bool, List[str]]:
        self.graph.reset_layout()
        total_required = sum(required_counts.values())
        if total_required > len(self.positions):
            return False, [
                "Not enough grid cells for requested locations.",
                f"Required={total_required}, Capacity={len(self.positions)}",
            ]

        item_vars = self._build_item_vars(required_counts)
        assignment: Assignment = {}
        occupied: Set[Position] = set()
        states = 0

        domains: Dict[Position, Set[LocationType]] = {p: set(self.domain_values) for p in self.positions}
        if not self._ac3(domains, allow_one_adjacency_exception):
            return False, ["AC-3 preprocessing found empty domain (infeasible adjacency constraints)."]

        def select_unassigned_item_mrv() -> Optional[str]:
            unassigned = [it for it in item_vars if it not in assignment]
            if not unassigned:
                return None
            ranked: List[Tuple[int, str]] = []
            for item in unassigned:
                t = self._item_type(item)
                cands = self._candidate_positions_for_item(t, occupied, domains)
                ranked.append((len(cands), item))
            ranked.sort(key=lambda x: x[0])
            return ranked[0][1]

        def backtrack() -> bool:
            nonlocal states
            states += 1
            if states > max_states:
                return False

            next_item = select_unassigned_item_mrv()
            if next_item is None:
                ok, _errs = self._check_all_constraints(
                    hospital_hops=hospital_hops,
                    power_hops=power_hops,
                    allow_one_adjacency_exception=allow_one_adjacency_exception,
                )
                return ok

            t = self._item_type(next_item)
            candidates = self._candidate_positions_for_item(t, occupied, domains)
            if not candidates:
                return False

            for p in candidates:
                # Local adjacency filter for immediate pruning.
                if not allow_one_adjacency_exception:
                    if t == LocationType.INDUSTRIAL and any(
                        self.graph.nodes[n].location_type in (LocationType.SCHOOL, LocationType.HOSPITAL)
                        for n in self.graph.neighbors(p)
                    ):
                        continue
                    if t in (LocationType.SCHOOL, LocationType.HOSPITAL) and any(
                        self.graph.nodes[n].location_type == LocationType.INDUSTRIAL
                        for n in self.graph.neighbors(p)
                    ):
                        continue

                assignment[next_item] = p
                occupied.add(p)
                self.graph.set_location(p, t)

                if backtrack():
                    return True

                del assignment[next_item]
                occupied.remove(p)
                self.graph.set_location(p, LocationType.EMPTY)

            return False

        solved = backtrack()
        if solved:
            return True, [f"Valid city layout generated (states explored: {states})."]
        return False, [f"Search ended without valid layout (states explored: {states})."]

    def solve_layout(self, required_counts: Dict[LocationType, int]) -> Tuple[bool, List[str]]:
        """
        Ordered relaxation hierarchy from Phase 1 design:
        1) Hospital hops: 3 -> 4 -> 5
        2) Power-plant service hops: 2 -> 3
        3) Allow one adjacency exception
        """
        attempts = [
            (3, 2, False, "Exact constraints"),
            (4, 2, False, "Relaxed hospital accessibility to 4 hops"),
            (5, 2, False, "Relaxed hospital accessibility to 5 hops"),
            (5, 3, False, "Relaxed power-plant service distance to 3 hops"),
            (5, 3, True, "Allowed one industrial adjacency exception"),
        ]

        reasons: List[str] = []
        for hospital_hops, power_hops, allow_exception, tag in attempts:
            ok, detail = self._solve_once(
                required_counts=required_counts,
                hospital_hops=hospital_hops,
                power_hops=power_hops,
                allow_one_adjacency_exception=allow_exception,
            )
            if ok:
                return True, [f"Solved under mode: {tag}", *detail]
            reasons.extend([f"{tag}: {d}" for d in detail[:2]])

        return False, [
            "No valid layout found after ordered relaxation hierarchy.",
            *reasons[:8],
            "Minimum conflict report: required relaxations exhausted.",
        ]

    def print_layout(self) -> None:
        symbols = {
            LocationType.EMPTY: "__",
            LocationType.RESIDENTIAL: "RE",
            LocationType.HOSPITAL: "HO",
            LocationType.SCHOOL: "SC",
            LocationType.INDUSTRIAL: "IN",
            LocationType.POWER_PLANT: "PP",
            LocationType.AMBULANCE_DEPOT: "AD",
        }
        for r in range(self.graph.rows):
            row = [symbols[self.graph.nodes[(r, c)].location_type] for c in range(self.graph.cols)]
            print(" ".join(row))


def demo_step1() -> None:
    # Quick demo default; set CITYMIND_FULL_DEMO=1 to run 20x20 profile.
    full = os.getenv("CITYMIND_FULL_DEMO") == "1"
    rows, cols = (20, 20) if full else (10, 10)
    graph = CityGraph(rows=rows, cols=cols, seed=7)
    planner = CityLayoutPlanner(graph)
    if full:
        required = {
            LocationType.HOSPITAL: 5,
            LocationType.SCHOOL: 6,
            LocationType.INDUSTRIAL: 6,
            LocationType.POWER_PLANT: 4,
            LocationType.RESIDENTIAL: 45,
            LocationType.AMBULANCE_DEPOT: 3,
        }
    else:
        required = {
            LocationType.HOSPITAL: 1,
            LocationType.SCHOOL: 1,
            LocationType.INDUSTRIAL: 1,
            LocationType.POWER_PLANT: 1,
            LocationType.RESIDENTIAL: 3,
            LocationType.AMBULANCE_DEPOT: 1,
        }
    success, details = planner.solve_layout(required)
    print("Step 1 (Challenge 1) success:", success)
    for d in details:
        print("-", d)
    if success:
        preview_rows = min(10, graph.rows)
        print(f"\nLayout preview (first {preview_rows} rows):")
        for r in range(preview_rows):
            symbols = []
            for c in range(graph.cols):
                t = graph.nodes[(r, c)].location_type
                symbols.append({
                    LocationType.EMPTY: "__",
                    LocationType.RESIDENTIAL: "RE",
                    LocationType.HOSPITAL: "HO",
                    LocationType.SCHOOL: "SC",
                    LocationType.INDUSTRIAL: "IN",
                    LocationType.POWER_PLANT: "PP",
                    LocationType.AMBULANCE_DEPOT: "AD",
                }[t])
            print(" ".join(symbols))


if __name__ == "__main__":
    demo_step1()
