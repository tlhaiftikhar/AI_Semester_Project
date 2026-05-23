from __future__ import annotations

import heapq
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


Position = Tuple[int, int]


@dataclass
class NodeState:
    location_type: str
    risk_level: str
    accessible: bool = True


class WeightedCityGraph:
    """
    Shared graph view for Challenge 3:
    - 4-neighbor roads
    - base road cost (1.0 standard, 0.8 via residential)
    - risk multiplier (Low=1.0, Medium=1.3, High=1.8)
    """

    RISK_MULTIPLIER: Dict[str, float] = {"Low": 1.0, "Medium": 1.3, "High": 1.8}

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.nodes: Dict[Position, NodeState] = {
            (r, c): NodeState(location_type="Empty", risk_level="Low", accessible=True)
            for r in range(rows)
            for c in range(cols)
        }
        self.blocked_edges: Set[frozenset[Position]] = set()

    def in_bounds(self, p: Position) -> bool:
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    def neighbors(self, p: Position) -> List[Position]:
        r, c = p
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        out = []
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
        ta = self.nodes[a].location_type
        tb = self.nodes[b].location_type
        base = 0.8 if ta == "Residential" or tb == "Residential" else 1.0
        # Use destination risk as travel burden for entering that cell.
        risk = self.RISK_MULTIPLIER.get(self.nodes[b].risk_level, 1.0)
        return base * risk


class AmbulancePlacementGA:
    """
    Challenge 3:
    - Place 3 ambulances
    - Objective: minimize worst-case weighted shortest-path response time
      from any residential cell to nearest ambulance.
    - Search strategy: Genetic Algorithm.
    """

    def __init__(
        self,
        graph: WeightedCityGraph,
        ambulance_count: int = 3,
        population_size: int = 100,
        generations: int = 200,
        tournament_k: int = 5,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.05,
        no_improve_limit: int = 30,
        seed: int = 42,
    ) -> None:
        self.graph = graph
        self.ambulance_count = ambulance_count
        self.population_size = population_size
        self.generations = generations
        self.tournament_k = tournament_k
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.no_improve_limit = no_improve_limit
        self.rng = random.Random(seed)

        self.residential_cells = [
            p for p, node in self.graph.nodes.items()
            if node.location_type == "Residential"
        ]
        self.candidate_cells = [
            p for p, node in self.graph.nodes.items()
            if node.accessible and node.location_type == "Residential"
        ]

        if len(self.candidate_cells) < ambulance_count:
            raise ValueError("Not enough accessible cells to place ambulances.")
        if not self.residential_cells:
            raise ValueError("No residential cells found for Challenge 3 objective.")

    def _dijkstra_from_source(self, src: Position) -> Dict[Position, float]:
        dist: Dict[Position, float] = {src: 0.0}
        pq: List[Tuple[float, Position]] = [(0.0, src)]
        while pq:
            cur_d, u = heapq.heappop(pq)
            if cur_d > dist.get(u, float("inf")):
                continue
            for v in self.graph.neighbors(u):
                nd = cur_d + self.graph.edge_cost(u, v)
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    def _fitness(self, individual: Tuple[Position, ...], cache: Dict[Position, Dict[Position, float]]) -> float:
        # Minimax objective: minimize worst residential response time.
        worst = 0.0
        for home in self.residential_cells:
            best = float("inf")
            for amb in individual:
                if amb not in cache:
                    cache[amb] = self._dijkstra_from_source(amb)
                best = min(best, cache[amb].get(home, float("inf")))
            worst = max(worst, best)
            if worst == float("inf"):
                # Unreachable resident: extremely bad solution.
                return -1e12
        return -worst  # maximize fitness => minimize worst response time

    def _random_individual(self) -> Tuple[Position, ...]:
        return tuple(self.rng.sample(self.candidate_cells, self.ambulance_count))

    def _tournament_select(self, population: List[Tuple[Position, ...]], fitnesses: List[float]) -> Tuple[Position, ...]:
        idxs = [self.rng.randrange(len(population)) for _ in range(self.tournament_k)]
        best_i = max(idxs, key=lambda i: fitnesses[i])
        return population[best_i]

    def _crossover(self, p1: Tuple[Position, ...], p2: Tuple[Position, ...]) -> Tuple[Position, ...]:
        if self.ambulance_count <= 1 or self.rng.random() > self.crossover_rate:
            return p1
        cut = self.rng.randrange(1, self.ambulance_count)
        child = list(p1[:cut] + p2[cut:])
        # Deduplicate while preserving length.
        used: Set[Position] = set()
        for i, gene in enumerate(child):
            if gene in used:
                replacement = self.rng.choice([c for c in self.candidate_cells if c not in used])
                child[i] = replacement
            used.add(child[i])
        return tuple(child)

    def _mutate(self, individual: Tuple[Position, ...]) -> Tuple[Position, ...]:
        genes = list(individual)
        used = set(genes)
        for i in range(len(genes)):
            if self.rng.random() < self.mutation_rate:
                pool = [c for c in self.candidate_cells if c not in used or c == genes[i]]
                new_gene = self.rng.choice(pool)
                used.discard(genes[i])
                genes[i] = new_gene
                used.add(new_gene)
        return tuple(genes)

    def solve(self, warm_start: Optional[Tuple[Position, ...]] = None) -> Dict[str, object]:
        population: List[Tuple[Position, ...]] = []
        if warm_start is not None and len(set(warm_start)) == self.ambulance_count:
            population.append(warm_start)
        while len(population) < self.population_size:
            population.append(self._random_individual())

        best_solution = population[0]
        best_fitness = -float("inf")
        no_improve = 0

        for _gen in range(self.generations):
            cache: Dict[Position, Dict[Position, float]] = {}
            fitnesses = [self._fitness(ind, cache) for ind in population]

            gen_best_i = max(range(len(population)), key=lambda i: fitnesses[i])
            gen_best = population[gen_best_i]
            gen_best_fit = fitnesses[gen_best_i]
            if gen_best_fit > best_fitness:
                best_fitness = gen_best_fit
                best_solution = gen_best
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= self.no_improve_limit:
                break

            next_pop: List[Tuple[Position, ...]] = [best_solution]  # elitism
            while len(next_pop) < self.population_size:
                p1 = self._tournament_select(population, fitnesses)
                p2 = self._tournament_select(population, fitnesses)
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                next_pop.append(child)
            population = next_pop

        return {
            "ambulance_positions": best_solution,
            "worst_case_response_time": -best_fitness,
            "fitness": best_fitness,
        }


def demo_step3() -> None:
    graph = WeightedCityGraph(rows=12, cols=12)

    # Synthetic city state for demonstration.
    residential = {
        (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4),
        (8, 7), (8, 8), (9, 7), (9, 8), (7, 8),
        (5, 10), (6, 10), (7, 10), (6, 9),
    }
    for p in residential:
        graph.nodes[p].location_type = "Residential"

    graph.nodes[(1, 1)].location_type = "Hospital"
    graph.nodes[(10, 10)].location_type = "Ambulance Depot"
    graph.nodes[(0, 11)].location_type = "Industrial"
    graph.nodes[(11, 0)].location_type = "Power Plant"

    # Risk map example from Challenge 5 integration.
    high_risk = {(8, 8), (8, 9), (9, 8), (9, 9)}
    medium_risk = {(5, 9), (6, 9), (7, 9), (6, 10)}
    for p in high_risk:
        graph.nodes[p].risk_level = "High"
    for p in medium_risk:
        graph.nodes[p].risk_level = "Medium"

    # Simulate blocked roads (flooding impact from integrated system).
    graph.blocked_edges.add(frozenset(((4, 4), (4, 5))))
    graph.blocked_edges.add(frozenset(((7, 7), (7, 8))))

    ga = AmbulancePlacementGA(
        graph=graph,
        ambulance_count=3,
        population_size=100,
        generations=200,
        tournament_k=5,
        crossover_rate=0.8,
        mutation_rate=0.05,
        no_improve_limit=30,
        seed=19,
    )
    result = ga.solve()

    print("Step 3 (Challenge 3) completed")
    print("Selected ambulance positions:", result["ambulance_positions"])
    print("Worst-case weighted response time:", round(float(result["worst_case_response_time"]), 3))


if __name__ == "__main__":
    demo_step3()
