from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Tuple

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler


Position = Tuple[int, int]


@dataclass
class NeighborhoodNode:
    location_type: str
    population_density: float
    incident_rate: float = 0.0
    risk_level: str = "Low"
    risk_multiplier: float = 1.0
    cluster_id: int = 0


class CrimeAwareCityGraph:
    """
    Shared graph segment for Challenge 5 integration.
    Risk predictions are written back here and become travel-cost multipliers.
    """

    RISK_TO_MULTIPLIER = {"Low": 1.0, "Medium": 1.3, "High": 1.8}
    LOCATION_CODE = {
        "Residential": 0,
        "Hospital": 1,
        "School": 2,
        "Industrial": 3,
        "Power Plant": 4,
        "Ambulance Depot": 5,
        "Empty": 6,
    }

    def __init__(self, rows: int, cols: int, seed: int = 42) -> None:
        self.rows = rows
        self.cols = cols
        self.rng = random.Random(seed)
        self.nodes: Dict[Position, NeighborhoodNode] = {}
        for r in range(rows):
            for c in range(cols):
                self.nodes[(r, c)] = NeighborhoodNode("Empty", 0.0)

    def in_bounds(self, p: Position) -> bool:
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    def neighbors(self, p: Position) -> List[Position]:
        r, c = p
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [x for x in candidates if self.in_bounds(x)]

    def edge_base_cost(self, a: Position, b: Position) -> float:
        if self.nodes[a].location_type == "Residential" or self.nodes[b].location_type == "Residential":
            return 0.8
        return 1.0

    def edge_effective_cost(self, a: Position, b: Position) -> float:
        return self.edge_base_cost(a, b) * self.nodes[b].risk_multiplier

    def set_risk(self, p: Position, risk_level: str) -> None:
        self.nodes[p].risk_level = risk_level
        self.nodes[p].risk_multiplier = self.RISK_TO_MULTIPLIER[risk_level]


class CrimeRiskPipeline:
    """
    Challenge 5 strict pipeline:
      1) K-Means clustering (unsupervised)
      2) Synthetic crime data generation
      3) Random Forest classification for risk level
      4) Feed predicted risk back into shared graph multipliers
      5) Allocate 10 police officers by predicted risk
    """

    def __init__(self, graph: CrimeAwareCityGraph, k_clusters: int = 4, seed: int = 42) -> None:
        self.graph = graph
        self.k_clusters = k_clusters
        self.seed = seed
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=k_clusters, random_state=seed, n_init=10)
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=seed)

    def _industrial_positions(self) -> List[Position]:
        return [p for p, n in self.graph.nodes.items() if n.location_type == "Industrial"]

    def _industrial_proximity(self, p: Position, industrial_cells: List[Position]) -> float:
        if not industrial_cells:
            return float(self.graph.rows + self.graph.cols)
        return float(min(abs(p[0] - i[0]) + abs(p[1] - i[1]) for i in industrial_cells))

    def _build_feature_rows(self) -> Tuple[List[Position], List[List[float]]]:
        industrial_cells = self._industrial_positions()
        positions: List[Position] = []
        features: List[List[float]] = []
        for p, node in self.graph.nodes.items():
            positions.append(p)
            features.append(
                [
                    node.population_density,
                    self._industrial_proximity(p, industrial_cells),
                    float(self.graph.LOCATION_CODE.get(node.location_type, 6)),
                ]
            )
        return positions, features

    def _compute_elbow_inertia(self, x_scaled: List[List[float]]) -> Dict[int, float]:
        """
        Compute elbow curve inertia values for k=2..6.
        Phase-1 design says k=4 validated by elbow method.
        """
        out: Dict[int, float] = {}
        for k in range(2, 7):
            km = KMeans(n_clusters=k, random_state=self.seed, n_init=10)
            km.fit(x_scaled)
            out[k] = float(km.inertia_)
        return out

    def _generate_synthetic_labels(
        self, positions: List[Position], features: List[List[float]], cluster_ids: List[int]
    ) -> List[str]:
        """
        Synthetic rule uses population density + industrial proximity + location type + cluster.
        """
        # Normalize helpers for scoring.
        densities = [f[0] for f in features]
        proximities = [f[1] for f in features]
        d_min, d_max = min(densities), max(densities)
        p_min, p_max = min(proximities), max(proximities)

        def norm(x: float, lo: float, hi: float) -> float:
            if hi <= lo:
                return 0.0
            return (x - lo) / (hi - lo)

        location_weight = {
            "Industrial": 0.35,
            "Residential": 0.30,
            "School": 0.20,
            "Hospital": 0.15,
            "Power Plant": 0.18,
            "Ambulance Depot": 0.12,
            "Empty": 0.05,
        }
        cluster_weight = {c: 0.08 * (c + 1) for c in range(self.k_clusters)}

        labels: List[str] = []
        for idx, p in enumerate(positions):
            node = self.graph.nodes[p]
            pop_norm = norm(features[idx][0], d_min, d_max)
            prox_norm = 1.0 - norm(features[idx][1], p_min, p_max)  # closer to industrial => higher risk
            incident_rate = (
                25.0 * pop_norm
                + 15.0 * prox_norm
                + 8.0 * location_weight[node.location_type]
                + 4.0 * cluster_weight.get(cluster_ids[idx], 0.0)
            )
            node.incident_rate = incident_rate
            base = (
                0.45 * pop_norm
                + 0.25 * prox_norm
                + location_weight[node.location_type]
                + cluster_weight.get(cluster_ids[idx], 0.0)
            )
            # Small controlled noise to avoid over-deterministic labels.
            score = base + random.Random(self.seed + idx).uniform(-0.04, 0.04)
            if score >= 0.72:
                labels.append("High")
            elif score >= 0.45:
                labels.append("Medium")
            else:
                labels.append("Low")
        return labels

    def run(self) -> Dict[str, object]:
        positions, features = self._build_feature_rows()
        x_scaled = self.scaler.fit_transform(features)
        elbow_inertia = self._compute_elbow_inertia(x_scaled.tolist())

        # 1) Unsupervised clustering.
        cluster_ids = self.kmeans.fit_predict(x_scaled).tolist()
        for i, p in enumerate(positions):
            self.graph.nodes[p].cluster_id = int(cluster_ids[i])

        # 2) Synthetic dataset labels.
        y_labels = self._generate_synthetic_labels(positions, features, cluster_ids)

        # 3) Supervised classification (cluster id included as feature).
        x_cls = [features[i] + [float(cluster_ids[i]), self.graph.nodes[positions[i]].incident_rate] for i in range(len(features))]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        cv_scores = cross_val_score(self.classifier, x_cls, y_labels, cv=cv, scoring="accuracy")
        self.classifier.fit(x_cls, y_labels)
        y_pred = self.classifier.predict(x_cls).tolist()

        # 4) Integrate predictions back to shared graph.
        for i, p in enumerate(positions):
            self.graph.set_risk(p, y_pred[i])

        # 5) Allocate 10 officers by predicted risk.
        risk_positions: Dict[str, List[Position]] = {"High": [], "Medium": [], "Low": []}
        for p, node in self.graph.nodes.items():
            risk_positions[node.risk_level].append(p)

        officers = 10
        allocation = {"High": 0, "Medium": 0, "Low": 0}
        if officers > 0:
            weights = {"High": 3, "Medium": 2, "Low": 1}
            total_weighted_cells = sum(weights[r] * len(risk_positions[r]) for r in allocation)
            if total_weighted_cells == 0:
                allocation["Low"] = officers
            else:
                # Proportional allocation with correction to sum to 10.
                for r in allocation:
                    allocation[r] = int(round(officers * (weights[r] * len(risk_positions[r])) / total_weighted_cells))
                while sum(allocation.values()) < officers:
                    best = max(allocation.keys(), key=lambda r: (weights[r] * len(risk_positions[r]), -allocation[r]))
                    allocation[best] += 1
                while sum(allocation.values()) > officers:
                    worst = min([r for r in allocation if allocation[r] > 0], key=lambda r: weights[r] * len(risk_positions[r]))
                    allocation[worst] -= 1

        return {
            "cluster_count": self.k_clusters,
            "elbow_inertia": elbow_inertia,
            "rf_cv_accuracy_mean": float(cv_scores.mean()),
            "rf_cv_accuracy_std": float(cv_scores.std()),
            "risk_counts": {r: len(v) for r, v in risk_positions.items()},
            "police_allocation": allocation,
        }


def demo_step5() -> None:
    graph = CrimeAwareCityGraph(rows=20, cols=20, seed=11)

    # Synthetic city layout state, compatible with earlier steps.
    rng = random.Random(11)
    location_choices = (
        ["Residential"] * 55
        + ["Industrial"] * 18
        + ["School"] * 22
        + ["Hospital"] * 10
        + ["Power Plant"] * 8
        + ["Ambulance Depot"] * 5
        + ["Empty"] * (400 - 118)
    )
    rng.shuffle(location_choices)

    for idx, p in enumerate(graph.nodes.keys()):
        loc = location_choices[idx]
        graph.nodes[p].location_type = loc
        if loc == "Residential":
            graph.nodes[p].population_density = rng.uniform(60, 100)
        elif loc == "Industrial":
            graph.nodes[p].population_density = rng.uniform(40, 70)
        elif loc in {"School", "Hospital"}:
            graph.nodes[p].population_density = rng.uniform(20, 50)
        elif loc in {"Power Plant", "Ambulance Depot"}:
            graph.nodes[p].population_density = rng.uniform(10, 30)
        else:
            graph.nodes[p].population_density = 0.0

    pipeline = CrimeRiskPipeline(graph=graph, k_clusters=4, seed=11)
    result = pipeline.run()

    print("Step 5 (Challenge 5) completed")
    print("Clusters used:", result["cluster_count"])
    print("Elbow inertia (k=2..6):", result["elbow_inertia"])
    print(
        "RF 5-fold CV accuracy:",
        round(float(result["rf_cv_accuracy_mean"]), 4),
        "+/-",
        round(float(result["rf_cv_accuracy_std"]), 4),
    )
    print("Predicted risk counts:", result["risk_counts"])
    print("Police allocation (10 officers):", result["police_allocation"])

    sample_a, sample_b = (5, 5), (5, 6)
    print(
        "Sample effective edge cost",
        f"{sample_a}->{sample_b}:",
        round(graph.edge_effective_cost(sample_a, sample_b), 3),
    )


if __name__ == "__main__":
    demo_step5()
