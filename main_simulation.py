from __future__ import annotations

import random
from typing import List, Optional, Tuple

from shared_city_graph import SharedCityGraph, Position
from phase2_step1_challenge1 import (
    CityGraph as Step1CityGraph,
    CityLayoutPlanner,
    LocationType,
)
from phase2_step2_challenge2 import CityRoadOptimizer
from phase2_step3_challenge3 import AmbulancePlacementGA, WeightedCityGraph
from phase2_step5_challenge5 import CrimeAwareCityGraph, CrimeRiskPipeline
from phase2_step4_challenge4 import DynamicCityGraph, EmergencyRouter


class CityMindSimulation:
    """
    Phase 2 system integration:
    - Single SharedCityGraph drives all challenges.
    - 20-step simulation:
        * Challenge 1 layout once
        * Challenge 2 road network once
        * Challenge 5 risk + multipliers update
        * Challenge 3 ambulance placement (and re-evaluation)
        * Challenge 4 dynamic routing while flood events occur
    - Live event log via SharedCityGraph subscription + decision-level entries.
    """

    def __init__(self, rows: int = 20, cols: int = 20, seed: int = 11) -> None:
        self.rows = rows
        self.cols = cols
        self.seed = seed
        self.rng = random.Random(seed)
        self.graph = SharedCityGraph(rows=rows, cols=cols, seed=seed, edge_risk_policy="max")
        self.event_log: List[dict] = []
        self.graph.subscribe(self._on_graph_event)

        self.ambulance_positions: Tuple[Position, ...] = tuple()
        self.team_position: Optional[Position] = None
        self.civilians_in_order: List[Position] = []
        self.civilian_index: int = 0

        self.dyn_graph: Optional[DynamicCityGraph] = None
        self.router: Optional[EmergencyRouter] = None

    def _on_graph_event(self, payload: dict) -> None:
        self.event_log.append({**payload, "source": "graph"})

    def log(self, step: Optional[int], event_type: str, detail: dict) -> None:
        self.event_log.append(
            {"step": step, "event_type": event_type, "detail": detail, "source": "system"}
        )

    def run_challenge1(self) -> bool:
        local = Step1CityGraph(rows=self.rows, cols=self.cols, seed=self.seed)
        planner = CityLayoutPlanner(local)
        required = {
            LocationType.HOSPITAL: 5,
            LocationType.SCHOOL: 6,
            LocationType.INDUSTRIAL: 6,
            LocationType.POWER_PLANT: 4,
            LocationType.RESIDENTIAL: 45,
            LocationType.AMBULANCE_DEPOT: 3,
        }
        ok, details = planner.solve_layout(required)
        if not ok:
            self.log(0, "challenge1_failed", {"details": details})
            return False
        for p, node in local.nodes.items():
            self.graph.set_location_type(p, node.location_type.value, auto_density=True, step=0)
        layout_summary = {
            t.value: sum(1 for n in local.nodes.values() if n.location_type == t)
            for t in LocationType
        }
        self.log(0, "challenge1_complete", {"summary": layout_summary})
        return True

    def run_challenge2(self) -> bool:
        location_types = {p: self.graph.nodes[p].location_type for p in self.graph.nodes}
        hospitals = [p for p, n in self.graph.nodes.items() if n.location_type == "Hospital"]
        depots = [p for p, n in self.graph.nodes.items() if n.location_type == "Ambulance Depot"]
        if not hospitals or not depots:
            self.log(0, "challenge2_failed", {"reason": "Missing hospital or ambulance depot."})
            return False

        optimizer = CityRoadOptimizer(
            rows=self.rows,
            cols=self.cols,
            location_types=location_types,
            primary_hospital=hospitals[0],
            ambulance_depot=depots[0],
        )
        network, info = optimizer.optimize_network()
        if info.get("status") != "ok":
            self.log(0, "challenge2_failed", info)
            return False

        edge_pairs = [(e.u, e.v) for e in network]
        self.graph.load_road_network(edge_pairs, step=0)
        self.log(
            0,
            "challenge2_complete",
            {
                "roads_selected": len(edge_pairs),
                "total_cost": round(sum(e.cost for e in network), 3),
                **info,
            },
        )
        return True

    def run_challenge5(self, step: int) -> bool:
        local = CrimeAwareCityGraph(rows=self.rows, cols=self.cols, seed=self.seed)
        for p, node in self.graph.nodes.items():
            local.nodes[p].location_type = node.location_type
            local.nodes[p].population_density = node.population_density

        pipeline = CrimeRiskPipeline(graph=local, k_clusters=4, seed=self.seed)
        result = pipeline.run()

        for p, lnode in local.nodes.items():
            self.graph.update_risk_index(p, lnode.risk_level, step=step)
            self.graph.set_cluster_id(p, lnode.cluster_id, step=step)
            self.graph.set_incident_rate(p, lnode.incident_rate, step=step)

        if self.dyn_graph is not None:
            for p, node in self.graph.nodes.items():
                self.dyn_graph.nodes[p].risk_multiplier = node.risk_multiplier

        self.log(
            step,
            "challenge5_complete",
            {
                "risk_counts": result["risk_counts"],
                "police_allocation": result["police_allocation"],
                "rf_cv_accuracy_mean": round(float(result["rf_cv_accuracy_mean"]), 4),
            },
        )
        return True

    def run_challenge3(self, step: int, warm_start: Optional[Tuple[Position, ...]] = None) -> bool:
        local = WeightedCityGraph(rows=self.rows, cols=self.cols)
        for p, node in self.graph.nodes.items():
            local.nodes[p].location_type = node.location_type
            local.nodes[p].risk_level = node.risk_level
            local.nodes[p].accessible = node.accessible
        for k, edge in self.graph.edges.items():
            if not edge.passable:
                local.blocked_edges.add(k)

        try:
            ga = AmbulancePlacementGA(
                graph=local,
                ambulance_count=3,
                population_size=100,
                generations=200,
                tournament_k=5,
                crossover_rate=0.8,
                mutation_rate=0.05,
                no_improve_limit=30,
                seed=self.seed + step,
            )
            result = ga.solve(warm_start=warm_start)
            positions = result["ambulance_positions"]
            if isinstance(positions, tuple):
                self.ambulance_positions = positions
            else:
                self.ambulance_positions = tuple(positions)
            self.log(
                step,
                "challenge3_complete",
                {
                    "ambulance_positions": list(self.ambulance_positions),
                    "worst_case_response_time": round(float(result["worst_case_response_time"]), 3),
                },
            )
            return True
        except Exception as exc:
            self.log(step, "challenge3_failed", {"error": str(exc)})
            return False

    def _build_dyn_graph(self) -> None:
        """Mirror the SharedCityGraph state into a DynamicCityGraph for Challenge 4 routing."""
        dyn = DynamicCityGraph(rows=self.rows, cols=self.cols)
        for p, node in self.graph.nodes.items():
            dyn.nodes[p].location_type = node.location_type
            dyn.nodes[p].risk_multiplier = node.risk_multiplier
            dyn.nodes[p].accessible = node.accessible
        for k, edge in self.graph.edges.items():
            if not edge.passable:
                dyn.blocked_edges.add(k)
        self.dyn_graph = dyn
        self.router = EmergencyRouter(dyn)

    def initialize_mission(self) -> None:
        hospitals = [p for p, n in self.graph.nodes.items() if n.location_type == "Hospital"]
        residentials = [
            p for p, n in self.graph.nodes.items()
            if n.location_type == "Residential" and n.accessible
        ]
        if not hospitals or not residentials:
            self.log(0, "mission_init_failed", {"reason": "Missing hospital or residential cells."})
            return

        cr = (self.rows - 1) / 2.0
        cc = (self.cols - 1) / 2.0
        hospitals_sorted = sorted(hospitals, key=lambda p: abs(p[0] - cr) + abs(p[1] - cc))
        self.team_position = hospitals_sorted[0]

        sample_size = min(3, len(residentials))
        pool = list(residentials)
        self.rng.shuffle(pool)
        budget_hops = 11
        ideal_leg = max(3, budget_hops // max(1, sample_size))
        chosen: List[Position] = []
        cur = self.team_position
        spent = 0
        for _ in range(sample_size):
            if not pool:
                break
            remaining_legs = sample_size - len(chosen)
            remaining_budget = max(1, budget_hops - spent)
            max_leg = max(2, remaining_budget // max(1, remaining_legs))
            ranked = sorted(
                pool,
                key=lambda p: (
                    abs((abs(p[0] - cur[0]) + abs(p[1] - cur[1])) - ideal_leg),
                    abs(p[0] - cur[0]) + abs(p[1] - cur[1]),
                ),
            )
            nxt = None
            for cand in ranked:
                d = abs(cand[0] - cur[0]) + abs(cand[1] - cur[1])
                if d <= max_leg:
                    nxt = cand
                    break
            if nxt is None:
                nxt = ranked[0]
            pool.remove(nxt)
            spent += abs(nxt[0] - cur[0]) + abs(nxt[1] - cur[1])
            chosen.append(nxt)
            cur = nxt
        self.civilians_in_order = chosen
        self.civilian_index = 0

        self._build_dyn_graph()
        first_dest = self.civilians_in_order[0]
        ok = bool(self.router and self.router.begin_mission(self.team_position, first_dest))

        self.log(
            0,
            "mission_initialized",
            {
                "team_start": self.team_position,
                "civilians_in_order": list(self.civilians_in_order),
                "router": "EmergencyRouter (Challenge 4)",
                "initial_path_ready": ok,
            },
        )

    def _mirror_road_change(self, u: Position, v: Position, passable: bool) -> None:
        """Forward shared-graph road updates into the dyn_graph so the router reacts immediately."""
        if self.dyn_graph is None:
            return
        self.dyn_graph.set_road_passable(u, v, passable)

    def _trigger_random_flood(self, step: int) -> None:
        if self.rng.random() >= 0.35:
            return
        passable_keys = [k for k, e in self.graph.edges.items() if e.passable]
        if not passable_keys:
            return
        k = self.rng.choice(passable_keys)
        u, v = tuple(k)
        self.graph.set_road_passable(u, v, False, step=step)
        self._mirror_road_change(u, v, False)
        self.log(step, "flood_event", {"u": u, "v": v})

    def step_simulation(self, step: int) -> None:
        self._trigger_random_flood(step)

        if step > 0 and step % 5 == 0:
            self.run_challenge3(step, warm_start=self.ambulance_positions)

        if self.civilian_index >= len(self.civilians_in_order) or self.team_position is None:
            self.log(step, "mission_idle", {"reason": "All civilians reached or no team."})
            return

        if self.router is None or self.dyn_graph is None:
            self.log(step, "mission_idle", {"reason": "Router not initialized."})
            return

        dest = self.civilians_in_order[self.civilian_index]
        if not self.graph.nodes[dest].accessible:
            self.log(step, "civilian_unreachable", {"civilian": dest})
            return

        if self.router.current_destination != dest:
            ok = self.router.begin_mission(self.team_position, dest)
            if not ok:
                self.log(step, "no_path_to_civilian", {"from": self.team_position, "to": dest})
                return

        next_pos = self.router.advance_one_hop()
        if next_pos is None:
            self.log(step, "no_path_to_civilian", {"from": self.team_position, "to": dest})
            return

        self.team_position = next_pos
        self.log(step, "team_moved", {"to": next_pos, "destination": dest, "router": "Ch4"})

        if next_pos == dest:
            self.log(step, "civilian_reached", {"civilian": dest, "index": self.civilian_index})
            self.civilian_index += 1
            if self.civilian_index < len(self.civilians_in_order):
                next_dest = self.civilians_in_order[self.civilian_index]
                if self.graph.nodes[next_dest].accessible:
                    self.router.begin_mission(next_pos, next_dest)

    def run(self, steps: int = 20) -> None:
        if not self.run_challenge1():
            return
        if not self.run_challenge2():
            return
        self.run_challenge5(step=0)
        self.run_challenge3(step=0)
        self.initialize_mission()
        for s in range(1, steps + 1):
            self.step_simulation(s)
        self.log(
            steps,
            "simulation_complete",
            {
                "civilians_reached": self.civilian_index,
                "total_civilians": len(self.civilians_in_order),
            },
        )

    def print_summary(self) -> None:
        printable = {
            "challenge1_complete",
            "challenge1_failed",
            "challenge2_complete",
            "challenge2_failed",
            "challenge3_complete",
            "challenge3_failed",
            "challenge5_complete",
            "mission_initialized",
            "mission_init_failed",
            "flood_event",
            "civilian_reached",
            "civilian_unreachable",
            "no_path_to_civilian",
            "mission_idle",
            "simulation_complete",
        }
        print(f"=== CityMind Simulation ({self.rows}x{self.cols}) ===")
        for entry in self.event_log:
            if entry.get("event_type") in printable:
                step = entry.get("step")
                etype = entry.get("event_type")
                detail = entry.get("detail")
                print(f"[step {step}] {etype}: {detail}")


def main() -> None:
    sim = CityMindSimulation(rows=20, cols=20, seed=11)
    sim.run(steps=20)
    sim.print_summary()


if __name__ == "__main__":
    main()
