"""
Time-shifted Co-activation Directed Graph (TCD-Graph).

This is the sparse CPU-side temporal ledger from ASTL/ISAL. The GPU still
performs dense MLX compute; this graph only keeps bounded relationship state
and emits small MLX control tensors for the next chunk.
"""

from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass
from typing import Deque

import mlx.core as mx


class DenseFloatState:
    """Dict-like dense float32 state for neuron-indexed TCD scalars."""

    def __init__(self, size: int) -> None:
        self._size = int(size)
        self._values = array("f", [0.0]) * self._size

    def clear(self) -> None:
        self._values = array("f", [0.0]) * self._size

    def get(self, key: int, default: float = 0.0) -> float:
        value = float(self._values[int(key)])
        return value if value != 0.0 else default

    def values(self):
        return (float(v) for v in self._values if v != 0.0)

    def items(self):
        return ((idx, float(v)) for idx, v in enumerate(self._values) if v != 0.0)

    def decay(self, factor: float, cutoff: float) -> None:
        factor = float(factor)
        cutoff = float(cutoff)
        vals = self._values
        for idx, value in enumerate(vals):
            if value == 0.0:
                continue
            decayed = value * factor
            vals[idx] = decayed if decayed > cutoff else 0.0

    def memory_bytes(self) -> int:
        return len(self._values) * self._values.itemsize

    def __getitem__(self, key: int) -> float:
        return float(self._values[int(key)])

    def __setitem__(self, key: int, value: float) -> None:
        self._values[int(key)] = float(value)

    def __bool__(self) -> bool:
        return any(v != 0.0 for v in self._values)


class DenseIntState:
    """Dict-like dense int32 state for neuron-indexed recency."""

    def __init__(self, size: int, default: int = -10_000) -> None:
        self._size = int(size)
        self._default = int(default)
        self._values = array("i", [self._default]) * self._size

    def clear(self) -> None:
        self._values = array("i", [self._default]) * self._size

    def get(self, key: int, default: int | None = None) -> int:
        value = int(self._values[int(key)])
        if value == self._default:
            return self._default if default is None else int(default)
        return value

    def memory_bytes(self) -> int:
        return len(self._values) * self._values.itemsize

    def __setitem__(self, key: int, value: int) -> None:
        self._values[int(key)] = int(value)


class CompactIncomingEdges:
    """Compact incoming edge list for one post neuron."""

    def __init__(self) -> None:
        self.pre_ids = array("I")
        self.strengths = array("f")
        self.last_seen = array("I")
        self.dts = array("B")
        self._index: dict[int, int] = {}

    def add_or_update(
        self,
        pre_id: int,
        credit: float,
        *,
        decay: float,
        step: int,
        dt: int,
    ) -> None:
        pre_id = int(pre_id)
        idx = self._index.get(pre_id)
        if idx is None:
            self._index[pre_id] = len(self.pre_ids)
            self.pre_ids.append(pre_id)
            self.strengths.append(min(1.0, float(credit)))
            self.last_seen.append(max(0, int(step)))
            self.dts.append(max(0, min(255, int(dt))))
            return
        self.strengths[idx] = min(1.0, self.strengths[idx] * float(decay) + float(credit))
        self.last_seen[idx] = max(0, int(step))
        self.dts[idx] = max(0, min(255, int(dt)))

    def adjust_strength(
        self,
        pre_id: int,
        *,
        add: float = 0.0,
        multiplier: float = 1.0,
        step: int | None = None,
        min_strength: float = 0.0,
    ) -> float:
        idx = self._index.get(int(pre_id))
        if idx is None:
            return 0.0
        old = float(self.strengths[idx])
        new = min(1.0, max(0.0, old * float(multiplier) + float(add)))
        if new < min_strength:
            new = 0.0
        if new == 0.0:
            self._keep_indices([i for i in range(len(self.pre_ids)) if i != idx])
            return -old
        self.strengths[idx] = new
        if step is not None:
            self.last_seen[idx] = max(0, int(step))
        return new - old

    def prune_topk(self, top_k: int) -> None:
        if len(self.pre_ids) <= top_k:
            return
        ranked = sorted(
            range(len(self.pre_ids)),
            key=lambda idx: (self.strengths[idx], self.last_seen[idx]),
            reverse=True,
        )[:top_k]
        self._keep_indices(ranked)

    def decay_edges(self, factor: float, min_strength: float) -> None:
        keep = [
            idx for idx, strength in enumerate(self.strengths)
            if strength * factor >= min_strength
        ]
        if len(keep) == len(self.pre_ids):
            for idx in range(len(self.strengths)):
                self.strengths[idx] *= factor
            return
        old_strengths = self.strengths
        self._keep_indices(keep)
        for idx in range(len(self.strengths)):
            self.strengths[idx] = old_strengths[keep[idx]] * factor

    def items(self):
        for idx, pre_id in enumerate(self.pre_ids):
            yield int(pre_id), float(self.strengths[idx]), int(self.last_seen[idx]), int(self.dts[idx])

    def memory_bytes(self) -> int:
        return (
            len(self.pre_ids) * self.pre_ids.itemsize
            + len(self.strengths) * self.strengths.itemsize
            + len(self.last_seen) * self.last_seen.itemsize
            + len(self.dts) * self.dts.itemsize
            + len(self._index) * 16
        )

    def _keep_indices(self, indices: list[int]) -> None:
        self.pre_ids = array("I", (self.pre_ids[idx] for idx in indices))
        self.strengths = array("f", (self.strengths[idx] for idx in indices))
        self.last_seen = array("I", (self.last_seen[idx] for idx in indices))
        self.dts = array("B", (self.dts[idx] for idx in indices))
        self._index = {int(pre_id): idx for idx, pre_id in enumerate(self.pre_ids)}

    def __len__(self) -> int:
        return len(self.pre_ids)


class CompactEdgeStore:
    """Incoming adjacency store with compact typed edge payloads."""

    def __init__(self) -> None:
        self._incoming: dict[int, CompactIncomingEdges] = {}

    def clear(self) -> None:
        self._incoming.clear()

    def add_or_update(
        self,
        post_id: int,
        pre_id: int,
        credit: float,
        *,
        decay: float,
        step: int,
        dt: int,
    ) -> None:
        incoming = self._incoming.setdefault(int(post_id), CompactIncomingEdges())
        incoming.add_or_update(pre_id, credit, decay=decay, step=step, dt=dt)

    def adjust_strength(
        self,
        post_id: int,
        pre_id: int,
        *,
        add: float = 0.0,
        multiplier: float = 1.0,
        step: int | None = None,
        min_strength: float = 0.0,
    ) -> float:
        incoming = self._incoming.get(int(post_id))
        if incoming is None:
            return 0.0
        delta = incoming.adjust_strength(
            pre_id,
            add=add,
            multiplier=multiplier,
            step=step,
            min_strength=min_strength,
        )
        if len(incoming) == 0:
            self._incoming.pop(int(post_id), None)
        return delta

    def prune_topk(self, post_id: int, top_k: int) -> None:
        incoming = self._incoming.get(int(post_id))
        if incoming is not None:
            incoming.prune_topk(top_k)

    def decay_all(self, factor: float, min_strength: float) -> None:
        for post_id, incoming in list(self._incoming.items()):
            incoming.decay_edges(factor, min_strength)
            if len(incoming) == 0:
                self._incoming.pop(post_id, None)

    def iter_edges(self):
        for post_id, incoming in self._incoming.items():
            for pre_id, strength, last_seen, dt in incoming.items():
                yield int(post_id), pre_id, strength, last_seen, dt

    def count(self) -> int:
        return sum(len(v) for v in self._incoming.values())

    def memory_bytes(self) -> int:
        return sum(v.memory_bytes() for v in self._incoming.values()) + len(self._incoming) * 16

    def __bool__(self) -> bool:
        return bool(self._incoming)


class CompactAssembly:
    """Dict-like compact assembly record used by dynamic TCD assemblies."""

    __slots__ = ("key", "members", "strength", "last_seen")

    def __init__(self, key: tuple[int, str], members: dict[int, float], strength: float, last_seen: float) -> None:
        self.key = key
        self.members = dict(members)
        self.strength = float(strength)
        self.last_seen = float(last_seen)

    def get(self, name: str, default=None):
        return getattr(self, name, default)

    def __getitem__(self, name: str):
        return getattr(self, name)

    def __setitem__(self, name: str, value) -> None:
        setattr(self, name, value)

    def memory_bytes(self) -> int:
        return 32 + len(self.members) * 12


@dataclass
class TCDGraphConfig:
    enabled: bool = False
    tau: int = 3
    top_k_per_post: int = 64
    max_events_per_component: int = 384
    event_selection_top_fraction: float = 0.75
    width_expansion_enabled: bool = True
    column_size: int = 128
    usage_decay: float = 0.985
    column_usage_decay: float = 0.985
    specialist_quota_fraction: float = 0.50
    cold_quota_fraction: float = 0.25
    association_quota_fraction: float = 0.15
    exploration_quota_fraction: float = 0.10
    cold_column_threshold: float = 0.03
    hot_column_threshold: float = 0.35
    specialist_rate_threshold: float = 0.12
    specialist_assoc_threshold: float = 0.35
    fatigue_specialist_discount: float = 0.70
    max_fatigue_penalty: float = 0.08
    max_novelty_bonus: float = 0.06
    max_specialist_bonus: float = 0.10
    max_hot_column_penalty: float = 0.04
    expansion_threshold_bias_cap: float = 0.06
    target_column_coverage: float = 0.65
    dynamic_assemblies_enabled: bool = True
    assembly_size_target: int = 64
    min_assemblies_per_component: int = 48
    target_assemblies_per_component: int = 72
    max_assemblies_per_component: int = 128
    max_memberships_per_neuron: int = 4
    max_active_assemblies_per_component: int = 4
    assembly_member_cap_multiplier: float = 1.5
    assembly_match_threshold: float = 0.24
    assembly_create_overlap_threshold: float = 0.34
    assembly_merge_threshold: float = 0.72
    assembly_split_gini_threshold: float = 0.65
    assembly_decay: float = 0.995
    membership_decay: float = 0.996
    assembly_min_strength: float = 0.04
    assembly_drive_gain: float = 0.22
    assembly_control_gain: float = 0.10
    min_event_rate: float = 0.003
    cofire_lr: float = 0.020
    temporal_lr: float = 0.035
    edge_decay: float = 0.995
    fatigue_decay: float = 0.94
    inhibition_decay: float = 0.82
    inhibition_recruitment: float = 0.45
    edge_control_gain: float = 0.12
    association_drive_gain: float = 0.35
    max_association_relief: float = 0.10
    residual_boost_gain: float = 0.18
    residual_ceiling: float = 1.06
    outcome_credit_enabled: bool = False
    positive_credit_gain: float = 0.08
    anti_credit_gain: float = 0.04
    target_credit_gain: float = 0.08
    pc_progress_credit_gain: float = 0.035
    artifact_negative_gain: float = 0.055
    generic_negative_gain: float = 0.025
    pc_error_credit_gain: float = 0.03
    max_credit_delta_per_step: float = 0.015
    credit_ema_decay: float = 0.92
    valence_clip: float = 1.0
    prediction_hint_gain: float = 1.0
    min_edge_strength: float = 1e-4
    threshold_gain: float = 0.35
    max_threshold_bias: float = 0.18
    residual_gain: float = 1.5
    residual_floor: float = 0.70
    control_dtype: str = "bfloat16"
    storage_backend: str = "legacy"

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "TCDGraphConfig":
        if not cfg:
            return cls(enabled=False)
        values = {k: v for k, v in cfg.items() if hasattr(cls, k)}
        return cls(**values)


class TCDGraph:
    """
    Bounded sparse temporal map.

    Edges are stored as incoming adjacency:
        post_id -> pre_id -> [strength, last_seen, dt]
    """

    def __init__(
        self,
        *,
        n_layers: int,
        dim: int,
        components_per_layer: int = 2,
        config: TCDGraphConfig | None = None,
    ) -> None:
        self.n_layers = int(n_layers)
        self.dim = int(dim)
        self.components_per_layer = int(components_per_layer)
        self.n_neurons = self.n_layers * self.components_per_layer * self.dim
        self.config = config or TCDGraphConfig()
        self._compact_storage = self.config.storage_backend == "compact"
        self.step = 0
        self._history: Deque[dict[tuple[int, str], list[tuple[int, float]]]] = deque(
            maxlen=max(1, int(self.config.tau))
        )
        self._edges = CompactEdgeStore() if self._compact_storage else {}
        self._fatigue = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        self._inhibition = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        self._edge_support = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        self._outgoing: dict[int, list[tuple[int, float]]] | dict[int, dict[int, float]] = {}
        self._association_drive = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        self._assemblies: dict[int, dict] = {}
        self._component_assemblies: dict[tuple[int, str], list[int]] = {}
        self._neuron_memberships: dict[int, dict[int, float]] = {}
        self._assembly_drive = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        self._next_assembly_id = 1
        self._selection_usage = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        self._column_usage: dict[tuple[int, int], float] = {}
        self._last_selected_step = DenseIntState(self.n_neurons) if self._compact_storage else {}
        self._control_cache: dict[tuple[int, str], tuple[mx.array, mx.array]] = {}
        self._last_eligibility: dict[tuple[int, int], float] = {}
        self._last_component_eligibility: dict[tuple[int, str], dict[tuple[int, int], float]] = {}
        self._credit_ema = 0.0
        self.last_stats: dict[str, float] = {
            "edges": 0.0,
            "active_events": 0.0,
            "candidate_events": 0.0,
            "cap_hits": 0.0,
            "profile_rate_max": 0.0,
            "edge_strength_max": 0.0,
            "edge_strength_mean": 0.0,
            "association_drive_max": 0.0,
            "association_drive_mean": 0.0,
            "fatigue_max": 0.0,
            "inhibition_max": 0.0,
            "threshold_bias_max": 0.0,
            "threshold_relief_max": 0.0,
            "residual_scale_min": 1.0,
            "residual_scale_max": 1.0,
            "selected_specialist": 0.0,
            "selected_cold": 0.0,
            "selected_assoc": 0.0,
            "selected_explore": 0.0,
            "column_coverage": 0.0,
            "column_usage_max": 0.0,
            "column_usage_mean": 0.0,
            "usage_max": 0.0,
            "fatigue_penalty_max": 0.0,
            "novelty_bonus_max": 0.0,
            "specialist_bonus_max": 0.0,
            "assembly_count": 0.0,
            "active_assemblies": 0.0,
            "assembly_memberships": 0.0,
            "assembly_drive_max": 0.0,
            "assembly_drive_mean": 0.0,
            "assembly_overlap_max": 0.0,
            "assembly_created": 0.0,
            "assembly_matched": 0.0,
            "assembly_weak_new": 0.0,
            "assembly_expired": 0.0,
            "assembly_pruned": 0.0,
            "assembly_per_component_min": 0.0,
            "assembly_per_component_max": 0.0,
            "outcome_valence": 0.0,
            "outcome_credit_ema": 0.0,
            "outcome_credit_positive": 0.0,
            "outcome_credit_negative": 0.0,
            "target_credit_positive": 0.0,
            "free_credit_negative": 0.0,
            "artifact_credit_negative": 0.0,
            "generic_credit_negative": 0.0,
            "target_edge_delta_positive": 0.0,
            "free_edge_delta_negative": 0.0,
            "artifact_edge_delta_negative": 0.0,
            "generic_edge_delta_negative": 0.0,
            "component_edge_delta_positive": 0.0,
            "component_edge_delta_negative": 0.0,
            "sse_credit_balance": 0.0,
            "target_credit_gate": 0.0,
            "outcome_edge_delta_positive": 0.0,
            "outcome_edge_delta_negative": 0.0,
            "eligibility_edges": 0.0,
            "component_credit_edges": 0.0,
            "prediction_hint_max": 0.0,
            "prediction_hint_mean": 0.0,
            "edge_store_mb": 0.0,
            "assembly_store_mb": 0.0,
            "state_store_mb": 0.0,
            "tcd_store_mb": 0.0,
        }

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def reset(self, *, clear_graph: bool = False) -> None:
        self._history.clear()
        self._control_cache.clear()
        self._last_eligibility.clear()
        self._last_component_eligibility.clear()
        self.step = 0
        if clear_graph:
            self._edges.clear()
            self._fatigue.clear()
            self._inhibition.clear()
            self._edge_support.clear()
            self._outgoing.clear()
            self._association_drive.clear()
            self._assemblies.clear()
            self._component_assemblies.clear()
            self._neuron_memberships.clear()
            self._assembly_drive.clear()
            self._next_assembly_id = 1
            self._selection_usage.clear()
            self._column_usage.clear()
            self._last_selected_step.clear()
            self._credit_ema = 0.0
        self.last_stats = {
            "edges": float(self.edge_count()),
            "active_events": 0.0,
            "candidate_events": 0.0,
            "cap_hits": 0.0,
            "profile_rate_max": 0.0,
            "edge_strength_max": 0.0,
            "edge_strength_mean": 0.0,
            "association_drive_max": 0.0,
            "association_drive_mean": 0.0,
            "fatigue_max": 0.0,
            "inhibition_max": 0.0,
            "threshold_bias_max": 0.0,
            "threshold_relief_max": 0.0,
            "residual_scale_min": 1.0,
            "residual_scale_max": 1.0,
            "selected_specialist": 0.0,
            "selected_cold": 0.0,
            "selected_assoc": 0.0,
            "selected_explore": 0.0,
            "column_coverage": 0.0,
            "column_usage_max": 0.0,
            "column_usage_mean": 0.0,
            "usage_max": 0.0,
            "fatigue_penalty_max": 0.0,
            "novelty_bonus_max": 0.0,
            "specialist_bonus_max": 0.0,
            "assembly_count": 0.0,
            "active_assemblies": 0.0,
            "assembly_memberships": 0.0,
            "assembly_drive_max": 0.0,
            "assembly_drive_mean": 0.0,
            "assembly_overlap_max": 0.0,
            "assembly_created": 0.0,
            "assembly_matched": 0.0,
            "assembly_weak_new": 0.0,
            "assembly_expired": 0.0,
            "assembly_pruned": 0.0,
            "assembly_per_component_min": 0.0,
            "assembly_per_component_max": 0.0,
            "outcome_valence": 0.0,
            "outcome_credit_ema": float(self._credit_ema),
            "outcome_credit_positive": 0.0,
            "outcome_credit_negative": 0.0,
            "target_credit_positive": 0.0,
            "free_credit_negative": 0.0,
            "artifact_credit_negative": 0.0,
            "generic_credit_negative": 0.0,
            "target_edge_delta_positive": 0.0,
            "free_edge_delta_negative": 0.0,
            "artifact_edge_delta_negative": 0.0,
            "generic_edge_delta_negative": 0.0,
            "component_edge_delta_positive": 0.0,
            "component_edge_delta_negative": 0.0,
            "sse_credit_balance": 0.0,
            "target_credit_gate": 0.0,
            "outcome_edge_delta_positive": 0.0,
            "outcome_edge_delta_negative": 0.0,
            "eligibility_edges": 0.0,
            "component_credit_edges": 0.0,
            "prediction_hint_max": 0.0,
            "prediction_hint_mean": 0.0,
            "edge_store_mb": 0.0,
            "assembly_store_mb": 0.0,
            "state_store_mb": 0.0,
            "tcd_store_mb": 0.0,
        }

    def state_dict(self) -> dict:
        """Serialize long-lived CPU-side TCD state; MLX control cache is rebuilt."""
        edges = []
        if isinstance(self._edges, CompactEdgeStore):
            edges = list(self._edges.iter_edges())
        else:
            for post_id, incoming in self._edges.items():
                for pre_id, edge in incoming.items():
                    edges.append((int(post_id), int(pre_id), float(edge[0]), int(edge[1]), int(edge[2])))

        assemblies = {
            int(aid): {
                "key": assembly.get("key"),
                "members": dict(assembly.get("members", {})),
                "strength": float(assembly.get("strength", 0.0)),
                "last_seen": float(assembly.get("last_seen", 0.0)),
            }
            for aid, assembly in self._assemblies.items()
        }

        return {
            "version": 1,
            "storage_backend": self.config.storage_backend,
            "n_layers": self.n_layers,
            "dim": self.dim,
            "components_per_layer": self.components_per_layer,
            "step": int(self.step),
            "next_assembly_id": int(self._next_assembly_id),
            "edges": edges,
            "fatigue": list(self._state_items(self._fatigue)),
            "inhibition": list(self._state_items(self._inhibition)),
            "edge_support": list(self._state_items(self._edge_support)),
            "association_drive": list(self._state_items(self._association_drive)),
            "assembly_drive": list(self._state_items(self._assembly_drive)),
            "selection_usage": list(self._state_items(self._selection_usage)),
            "column_usage": list(self._column_usage.items()),
            "last_selected_step": list(self._int_state_items(self._last_selected_step)),
            "credit_ema": float(self._credit_ema),
            "assemblies": assemblies,
            "component_assemblies": list(self._component_assemblies.items()),
            "neuron_memberships": {
                int(gid): dict(links)
                for gid, links in self._neuron_memberships.items()
            },
        }

    def load_state_dict(self, state: dict) -> bool:
        """Restore TCD state. Return False on incompatible graph/backend."""
        if not state:
            return False
        if int(state.get("n_layers", -1)) != self.n_layers:
            return False
        if int(state.get("dim", -1)) != self.dim:
            return False
        if int(state.get("components_per_layer", -1)) != self.components_per_layer:
            return False
        if state.get("storage_backend") != self.config.storage_backend:
            return False

        self.reset(clear_graph=True)
        self.step = int(state.get("step", 0))
        self._next_assembly_id = int(state.get("next_assembly_id", 1))

        if isinstance(self._edges, CompactEdgeStore):
            for post_id, pre_id, strength, last_seen, dt in state.get("edges", []):
                self._edges.add_or_update(
                    int(post_id),
                    int(pre_id),
                    float(strength),
                    decay=0.0,
                    step=int(last_seen),
                    dt=int(dt),
                )
        else:
            for post_id, pre_id, strength, last_seen, dt in state.get("edges", []):
                self._edges.setdefault(int(post_id), {})[int(pre_id)] = [
                    float(strength),
                    float(last_seen),
                    float(dt),
                ]

        self._restore_float_state(self._fatigue, state.get("fatigue", []))
        self._restore_float_state(self._inhibition, state.get("inhibition", []))
        self._restore_float_state(self._selection_usage, state.get("selection_usage", []))
        self._column_usage = {
            tuple(key): float(value)
            for key, value in state.get("column_usage", [])
        }
        self._restore_int_state(self._last_selected_step, state.get("last_selected_step", []))
        self._credit_ema = float(state.get("credit_ema", 0.0))

        self._assemblies.clear()
        for aid, assembly in state.get("assemblies", {}).items():
            key = tuple(assembly.get("key"))
            members = {int(gid): float(weight) for gid, weight in assembly.get("members", {}).items()}
            if self._compact_storage:
                self._assemblies[int(aid)] = CompactAssembly(
                    key,
                    members,
                    float(assembly.get("strength", 0.0)),
                    float(assembly.get("last_seen", 0.0)),
                )
            else:
                self._assemblies[int(aid)] = {
                    "key": key,
                    "members": members,
                    "strength": float(assembly.get("strength", 0.0)),
                    "last_seen": float(assembly.get("last_seen", 0.0)),
                }
        self._component_assemblies = {
            tuple(key): [int(aid) for aid in assembly_ids]
            for key, assembly_ids in state.get("component_assemblies", [])
        }
        self._neuron_memberships = {
            int(gid): {int(aid): float(weight) for aid, weight in links.items()}
            for gid, links in state.get("neuron_memberships", {}).items()
        }

        self._rebuild_edge_support()
        self._restore_float_state(self._association_drive, state.get("association_drive", []))
        self._restore_float_state(self._assembly_drive, state.get("assembly_drive", []))
        self._refresh_control_cache()
        self.last_stats["edges"] = float(self.edge_count())
        self._refresh_assembly_stats()
        return True

    @staticmethod
    def _state_items(state) -> list[tuple[int, float]]:
        if hasattr(state, "items"):
            return [(int(k), float(v)) for k, v in state.items()]
        return []

    @staticmethod
    def _int_state_items(state) -> list[tuple[int, int]]:
        if isinstance(state, DenseIntState):
            return [
                (idx, int(value))
                for idx, value in enumerate(state._values)
                if int(value) != state._default
            ]
        if isinstance(state, dict):
            return [(int(k), int(v)) for k, v in state.items()]
        return []

    @staticmethod
    def _restore_float_state(target, items) -> None:
        target.clear()
        for key, value in items:
            target[int(key)] = float(value)

    @staticmethod
    def _restore_int_state(target, items) -> None:
        target.clear()
        for key, value in items:
            target[int(key)] = int(value)

    def begin_recording_step(self) -> None:
        """Reset per-snapshot event counters before profiles are recorded."""
        self._decay_width_state()
        self.last_stats["active_events"] = 0.0
        self.last_stats["candidate_events"] = 0.0
        self.last_stats["cap_hits"] = 0.0
        self.last_stats["profile_rate_max"] = 0.0
        self.last_stats["selected_specialist"] = 0.0
        self.last_stats["selected_cold"] = 0.0
        self.last_stats["selected_assoc"] = 0.0
        self.last_stats["selected_explore"] = 0.0
        self.last_stats["fatigue_penalty_max"] = 0.0
        self.last_stats["novelty_bonus_max"] = 0.0
        self.last_stats["specialist_bonus_max"] = 0.0
        self.last_stats["active_assemblies"] = 0.0
        self.last_stats["assembly_overlap_max"] = 0.0
        self.last_stats["assembly_created"] = 0.0
        self.last_stats["assembly_matched"] = 0.0
        self.last_stats["assembly_weak_new"] = 0.0
        self.last_stats["assembly_expired"] = 0.0
        self.last_stats["assembly_pruned"] = 0.0

    def component_offset(self, layer_idx: int, component: str) -> int:
        comp_idx = 0 if component == "att" else 1
        return (layer_idx * self.components_per_layer + comp_idx) * self.dim

    def record_component_profile(
        self,
        layer_idx: int,
        component: str,
        spike_profile: mx.array,
    ) -> list[tuple[int, float]]:
        if not self.enabled:
            return []
        profile = spike_profile.astype(mx.float32)
        profile_max = mx.max(profile)
        mx.eval(profile_max)
        self.last_stats["profile_rate_max"] = max(
            self.last_stats.get("profile_rate_max", 0.0),
            float(profile_max.item()),
        )
        mask = profile > self.config.min_event_rate
        local_ids = self._nonzero_indices(mask)
        if local_ids.size == 0:
            return []
        mx.eval(local_ids)
        rates = profile[local_ids]
        mx.eval(rates)
        ids = self._to_int_list(local_ids)
        vals = self._to_float_list(rates)
        self.last_stats["candidate_events"] += float(len(ids))
        offset = self.component_offset(layer_idx, component)
        if len(ids) > self.config.max_events_per_component:
            self.last_stats["cap_hits"] += 1.0
            ids, vals = self._select_component_events(ids, vals, offset=offset)
        self._record_selection_usage(offset, ids)
        return [(offset + i, max(0.0, min(1.0, v))) for i, v in zip(ids, vals)]

    def update_from_snapshot(
        self,
        snapshot: dict[tuple[int, str], list[tuple[int, float]]],
    ) -> None:
        if not self.enabled:
            return
        self.step += 1
        self._last_eligibility.clear()
        self._last_component_eligibility.clear()
        active_events = sum(len(v) for v in snapshot.values())
        if active_events == 0:
            self._decay_state()
            self._decay_assemblies()
            self._decay_edges()
            self._association_drive.clear()
            self._assembly_drive.clear()
            self._history.append(snapshot)
            self._refresh_control_cache()
            return

        self._decay_state()
        self._decay_assemblies()
        self._decay_edges()
        for events in snapshot.values():
            for neuron_id, rate in events:
                self._fatigue[neuron_id] = min(
                    1.0,
                    self._fatigue.get(neuron_id, 0.0)
                    + (1.0 - self.config.fatigue_decay) * rate,
                )

        self._update_dynamic_assemblies(snapshot)
        for key, post_events in snapshot.items():
            pre_events: list[tuple[int, float]] = []
            for pre_key in self._candidate_pre_keys(key):
                pre_events.extend(snapshot.get(pre_key, []))
            self._update_edges(pre_events, post_events, dt=0, component_key=key)

        for dt, previous in enumerate(reversed(self._history), start=1):
            if dt > self.config.tau:
                break
            for key, post_events in snapshot.items():
                pre_keys = self._candidate_pre_keys(key)
                pre_events: list[tuple[int, float]] = []
                for pre_key in pre_keys:
                    pre_events.extend(previous.get(pre_key, []))
                self._update_edges(pre_events, post_events, dt=dt, component_key=key)

        self._rebuild_edge_support()
        self._rebuild_association_drive(snapshot)
        self._rebuild_assembly_drive(snapshot)
        self._history.append(snapshot)
        self._refresh_control_cache()
        self.last_stats["active_events"] = float(active_events)
        self.last_stats["eligibility_edges"] = float(len(self._last_eligibility))
        self.last_stats["component_credit_edges"] = float(
            sum(len(v) for v in self._last_component_eligibility.values())
        )
        self.last_stats["edges"] = float(self.edge_count())
        self._refresh_assembly_stats()

    def threshold_bias(self, layer_idx: int, component: str) -> mx.array | None:
        if not self.enabled:
            return None
        return self._control_cache.get((layer_idx, component), (None, None))[0]

    def residual_scale(self, layer_idx: int, component: str) -> mx.array | None:
        if not self.enabled:
            return None
        return self._control_cache.get((layer_idx, component), (None, None))[1]

    def prediction_hint(self, layer_idx: int) -> mx.array | None:
        """Return a BF16 per-layer hint from TCD association/assembly drive."""
        if not self.enabled:
            return None
        vals = []
        hint_max = 0.0
        hint_sum = 0.0
        for local_id in range(self.dim):
            best = 0.0
            for component in ("att", "ffn"):
                gid = self.component_offset(layer_idx, component) + local_id
                best = max(
                    best,
                    self._association_drive.get(gid, 0.0),
                    self._assembly_drive.get(gid, 0.0),
                    self._edge_support.get(gid, 0.0) * 0.25,
                )
            value = min(1.0, best * self.config.prediction_hint_gain)
            vals.append(value)
            hint_max = max(hint_max, value)
            hint_sum += value
        dtype = mx.bfloat16 if self.config.control_dtype == "bfloat16" else mx.float32
        self.last_stats["prediction_hint_max"] = max(
            self.last_stats.get("prediction_hint_max", 0.0),
            float(hint_max),
        )
        self.last_stats["prediction_hint_mean"] = max(
            self.last_stats.get("prediction_hint_mean", 0.0),
            hint_sum / max(1, self.dim),
        )
        return mx.array(vals, dtype=dtype)

    def component_eligibility_count(
        self,
        component_valence: dict[tuple[int, str], float] | None,
    ) -> int:
        """Return how many current eligibility edges match the requested components."""
        if not component_valence:
            return 0
        return int(
            sum(
                len(self._last_component_eligibility.get(tuple(comp_key), {}))
                for comp_key in component_valence
            )
        )

    def apply_outcome_credit(
        self,
        valence: float,
        component_valence: dict[tuple[int, str], float] | None = None,
        *,
        target_valence: float | None = None,
        free_valence: float | None = None,
        artifact_valence: float | None = None,
        generic_valence: float | None = None,
        allow_positive: bool = True,
    ) -> dict[str, float]:
        """Apply output-level three-factor credit to edges from the last update."""
        if not self.enabled or not self.config.outcome_credit_enabled:
            return {
                "valence": 0.0,
                "credit_ema": float(self._credit_ema),
                "positive": 0.0,
                "negative": 0.0,
                "target_positive": 0.0,
                "free_negative": 0.0,
                "artifact_negative": 0.0,
                "generic_negative": 0.0,
                "delta_positive": 0.0,
                "delta_negative": 0.0,
                "target_delta_positive": 0.0,
                "free_delta_negative": 0.0,
                "artifact_delta_negative": 0.0,
                "generic_delta_negative": 0.0,
                "component_delta_positive": 0.0,
                "component_delta_negative": 0.0,
                "eligibility_edges": float(len(self._last_eligibility)),
                "component_credit_edges": 0.0,
            }
        clipped = max(
            -self.config.valence_clip,
            min(self.config.valence_clip, float(valence)),
        )
        self._credit_ema = (
            self.config.credit_ema_decay * self._credit_ema
            + (1.0 - self.config.credit_ema_decay) * clipped
        )
        target_clip = max(
            0.0,
            min(self.config.valence_clip, float(target_valence if target_valence is not None else clipped)),
        )
        free_clip = max(
            -self.config.valence_clip,
            min(0.0, float(free_valence if free_valence is not None else clipped)),
        )
        artifact_clip = max(
            -self.config.valence_clip,
            min(0.0, float(artifact_valence if artifact_valence is not None else 0.0)),
        )
        generic_clip = max(
            -self.config.valence_clip,
            min(0.0, float(generic_valence if generic_valence is not None else 0.0)),
        )
        pos_credit = (target_clip if allow_positive else 0.0) * self.config.target_credit_gain
        neg_credit = max(0.0, -free_clip) * self.config.anti_credit_gain
        artifact_neg_credit = max(0.0, -artifact_clip) * self.config.artifact_negative_gain
        generic_neg_credit = max(0.0, -generic_clip) * self.config.generic_negative_gain
        delta_pos = 0.0
        delta_neg = 0.0
        target_delta_pos = 0.0
        free_delta_neg = 0.0
        artifact_delta_neg = 0.0
        generic_delta_neg = 0.0
        component_delta_pos = 0.0
        component_delta_neg = 0.0
        if self._last_eligibility:
            component_credit_edges = 0
            for (post_id, pre_id), eligibility in self._last_eligibility.items():
                if neg_credit > 0.0:
                    multiplier = max(
                        0.0,
                        1.0 - min(self.config.max_credit_delta_per_step, neg_credit * eligibility),
                    )
                    delta = self._adjust_edge_strength(
                        post_id,
                        pre_id,
                        add=0.0,
                        multiplier=multiplier,
                    )
                    delta_neg += max(0.0, -delta)
                    free_delta_neg += max(0.0, -delta)
                if artifact_neg_credit > 0.0:
                    multiplier = max(
                        0.0,
                        1.0 - min(self.config.max_credit_delta_per_step, artifact_neg_credit * eligibility),
                    )
                    delta = self._adjust_edge_strength(
                        post_id,
                        pre_id,
                        add=0.0,
                        multiplier=multiplier,
                    )
                    delta_neg += max(0.0, -delta)
                    artifact_delta_neg += max(0.0, -delta)
                if generic_neg_credit > 0.0:
                    multiplier = max(
                        0.0,
                        1.0 - min(self.config.max_credit_delta_per_step, generic_neg_credit * eligibility),
                    )
                    delta = self._adjust_edge_strength(
                        post_id,
                        pre_id,
                        add=0.0,
                        multiplier=multiplier,
                    )
                    delta_neg += max(0.0, -delta)
                    generic_delta_neg += max(0.0, -delta)
            if component_valence:
                for comp_key, raw_comp_valence in component_valence.items():
                    edges = self._last_component_eligibility.get(tuple(comp_key), {})
                    if not edges:
                        continue
                    component_credit_edges += len(edges)
                    comp_clipped = max(
                        -self.config.valence_clip,
                        min(self.config.valence_clip, float(raw_comp_valence)),
                    )
                    comp_pos = max(0.0, comp_clipped) * self.config.pc_progress_credit_gain
                    comp_neg = max(0.0, -comp_clipped) * self.config.pc_error_credit_gain
                    if comp_neg > 0.0:
                        for (post_id, pre_id), eligibility in edges.items():
                            multiplier = max(
                                0.0,
                                1.0 - min(self.config.max_credit_delta_per_step, comp_neg * eligibility),
                            )
                            delta = self._adjust_edge_strength(
                                post_id,
                                pre_id,
                                add=0.0,
                                multiplier=multiplier,
                            )
                            delta_neg += max(0.0, -delta)
                            component_delta_neg += max(0.0, -delta)
            for (post_id, pre_id), eligibility in self._last_eligibility.items():
                if pos_credit > 0.0:
                    delta = self._adjust_edge_strength(
                        post_id,
                        pre_id,
                        add=min(self.config.max_credit_delta_per_step, pos_credit * eligibility),
                        multiplier=1.0,
                    )
                    delta_pos += max(0.0, delta)
                    target_delta_pos += max(0.0, delta)
            if component_valence:
                for comp_key, raw_comp_valence in component_valence.items():
                    edges = self._last_component_eligibility.get(tuple(comp_key), {})
                    if not edges:
                        continue
                    comp_clipped = max(
                        -self.config.valence_clip,
                        min(self.config.valence_clip, float(raw_comp_valence)),
                    )
                    comp_pos = max(0.0, comp_clipped) * self.config.pc_progress_credit_gain
                    if comp_pos > 0.0:
                        for (post_id, pre_id), eligibility in edges.items():
                            delta = self._adjust_edge_strength(
                                post_id,
                                pre_id,
                                add=min(self.config.max_credit_delta_per_step, comp_pos * eligibility),
                                multiplier=1.0,
                            )
                            delta_pos += max(0.0, delta)
                            component_delta_pos += max(0.0, delta)
            self._rebuild_edge_support()
            self._refresh_control_cache()
        else:
            component_credit_edges = 0

        self.last_stats["outcome_valence"] = float(clipped)
        self.last_stats["outcome_credit_ema"] = float(self._credit_ema)
        self.last_stats["outcome_credit_positive"] = float(pos_credit)
        self.last_stats["outcome_credit_negative"] = float(neg_credit + artifact_neg_credit + generic_neg_credit)
        self.last_stats["target_credit_positive"] = float(pos_credit)
        self.last_stats["free_credit_negative"] = float(neg_credit)
        self.last_stats["artifact_credit_negative"] = float(artifact_neg_credit)
        self.last_stats["generic_credit_negative"] = float(generic_neg_credit)
        self.last_stats["outcome_edge_delta_positive"] = float(delta_pos)
        self.last_stats["outcome_edge_delta_negative"] = float(delta_neg)
        self.last_stats["target_edge_delta_positive"] = float(target_delta_pos)
        self.last_stats["free_edge_delta_negative"] = float(free_delta_neg)
        self.last_stats["artifact_edge_delta_negative"] = float(artifact_delta_neg)
        self.last_stats["generic_edge_delta_negative"] = float(generic_delta_neg)
        self.last_stats["component_edge_delta_positive"] = float(component_delta_pos)
        self.last_stats["component_edge_delta_negative"] = float(component_delta_neg)
        total_negative_delta = free_delta_neg + artifact_delta_neg + generic_delta_neg
        self.last_stats["sse_credit_balance"] = float(
            target_delta_pos / max(1e-9, target_delta_pos + total_negative_delta)
        ) if (target_delta_pos + total_negative_delta) > 0.0 else 0.0
        self.last_stats["target_credit_gate"] = 1.0 if allow_positive and pos_credit > 0.0 else 0.0
        self.last_stats["eligibility_edges"] = float(len(self._last_eligibility))
        self.last_stats["component_credit_edges"] = float(component_credit_edges)
        return {
            "valence": float(clipped),
            "credit_ema": float(self._credit_ema),
            "positive": float(pos_credit),
            "negative": float(neg_credit + artifact_neg_credit + generic_neg_credit),
            "target_positive": float(pos_credit),
            "free_negative": float(neg_credit),
            "artifact_negative": float(artifact_neg_credit),
            "generic_negative": float(generic_neg_credit),
            "delta_positive": float(delta_pos),
            "delta_negative": float(delta_neg),
            "target_delta_positive": float(target_delta_pos),
            "free_delta_negative": float(free_delta_neg),
            "artifact_delta_negative": float(artifact_delta_neg),
            "generic_delta_negative": float(generic_delta_neg),
            "component_delta_positive": float(component_delta_pos),
            "component_delta_negative": float(component_delta_neg),
            "eligibility_edges": float(len(self._last_eligibility)),
            "component_credit_edges": float(component_credit_edges),
        }

    def edge_count(self) -> int:
        if isinstance(self._edges, CompactEdgeStore):
            return self._edges.count()
        return sum(len(v) for v in self._edges.values())

    def stats(self) -> dict[str, float]:
        out = dict(self.last_stats)
        out["edges"] = float(self.edge_count())
        out["memory_mb_est"] = out["edges"] * 24.0 / (1024.0 * 1024.0)
        edge_mb = self._edge_store_memory_bytes() / (1024.0 * 1024.0)
        assembly_mb = self._assembly_store_memory_bytes() / (1024.0 * 1024.0)
        state_mb = self._state_store_memory_bytes() / (1024.0 * 1024.0)
        out["edge_store_mb"] = edge_mb
        out["assembly_store_mb"] = assembly_mb
        out["state_store_mb"] = state_mb
        out["tcd_store_mb"] = edge_mb + assembly_mb + state_mb
        if self._column_usage:
            vals = list(self._column_usage.values())
            active_cols = sum(1 for v in vals if v > self.config.cold_column_threshold)
            total_cols = self.n_layers * self.components_per_layer * max(
                1,
                (self.dim + max(1, self.config.column_size) - 1)
                // max(1, self.config.column_size),
            )
            out["column_coverage"] = float(active_cols) / float(max(1, total_cols))
            out["column_usage_max"] = max(vals, default=0.0)
            out["column_usage_mean"] = sum(vals) / len(vals)
        if self._selection_usage:
            out["usage_max"] = max(self._selection_usage.values(), default=0.0)
        out["assembly_count"] = float(len(self._assemblies))
        out["assembly_memberships"] = float(
            sum(len(v) for v in self._neuron_memberships.values())
        )
        return out

    def _edge_store_memory_bytes(self) -> int:
        if isinstance(self._edges, CompactEdgeStore):
            return self._edges.memory_bytes()
        return self.edge_count() * 72

    def _assembly_store_memory_bytes(self) -> int:
        total = 0
        for assembly in self._assemblies.values():
            if isinstance(assembly, CompactAssembly):
                total += assembly.memory_bytes()
            else:
                total += 64 + len(assembly.get("members", {})) * 32
        total += sum(len(v) for v in self._component_assemblies.values()) * 4
        total += sum(len(v) for v in self._neuron_memberships.values()) * 16
        return total

    def _state_store_memory_bytes(self) -> int:
        total = 0
        for state in (
            self._fatigue,
            self._inhibition,
            self._edge_support,
            self._association_drive,
            self._assembly_drive,
            self._selection_usage,
            self._last_selected_step,
        ):
            if hasattr(state, "memory_bytes"):
                total += state.memory_bytes()
            elif isinstance(state, dict):
                total += len(state) * 32
        total += len(self._column_usage) * 32
        return total

    def _candidate_pre_keys(self, key: tuple[int, str]) -> list[tuple[int, str]]:
        layer_idx, component = key
        keys = [key]
        if component == "ffn":
            keys.append((layer_idx, "att"))
        elif layer_idx > 0:
            keys.append((layer_idx - 1, "ffn"))
        return keys

    def _update_edges(
        self,
        pre_events: list[tuple[int, float]],
        post_events: list[tuple[int, float]],
        *,
        dt: int,
        component_key: tuple[int, str] | None = None,
    ) -> None:
        if not pre_events or not post_events:
            return
        lr = self.config.cofire_lr if dt == 0 else self.config.temporal_lr / max(1, dt)
        for post_id, post_rate in post_events:
            recruit = 0.0
            if isinstance(self._edges, CompactEdgeStore):
                for pre_id, pre_rate in pre_events:
                    if pre_id == post_id:
                        continue
                    credit = lr * pre_rate * post_rate
                    eligibility = min(1.0, max(0.0, pre_rate * post_rate / max(1, dt + 1)))
                    if eligibility > 0.0:
                        key = (int(post_id), int(pre_id))
                        self._last_eligibility[key] = min(
                            1.0,
                            self._last_eligibility.get(key, 0.0) + eligibility,
                        )
                        if component_key is not None:
                            comp_edges = self._last_component_eligibility.setdefault(tuple(component_key), {})
                            comp_edges[key] = min(1.0, comp_edges.get(key, 0.0) + eligibility)
                    self._edges.add_or_update(
                        post_id,
                        pre_id,
                        credit,
                        decay=self.config.edge_decay,
                        step=self.step,
                        dt=dt,
                    )
                    recruit += credit
                self._edges.prune_topk(post_id, self.config.top_k_per_post)
            else:
                incoming = self._edges.setdefault(post_id, {})
                for pre_id, pre_rate in pre_events:
                    if pre_id == post_id:
                        continue
                    credit = lr * pre_rate * post_rate
                    eligibility = min(1.0, max(0.0, pre_rate * post_rate / max(1, dt + 1)))
                    if eligibility > 0.0:
                        key = (int(post_id), int(pre_id))
                        self._last_eligibility[key] = min(
                            1.0,
                            self._last_eligibility.get(key, 0.0) + eligibility,
                        )
                        if component_key is not None:
                            comp_edges = self._last_component_eligibility.setdefault(tuple(component_key), {})
                            comp_edges[key] = min(1.0, comp_edges.get(key, 0.0) + eligibility)
                    edge = incoming.get(pre_id)
                    if edge is None:
                        incoming[pre_id] = [min(1.0, credit), float(self.step), float(dt)]
                    else:
                        edge[0] = min(1.0, edge[0] * self.config.edge_decay + credit)
                        edge[1] = float(self.step)
                        edge[2] = float(dt)
                    recruit += credit
                if len(incoming) > self.config.top_k_per_post:
                    keep = sorted(
                        incoming.items(),
                        key=lambda kv: (kv[1][0], kv[1][1]),
                        reverse=True,
                    )[: self.config.top_k_per_post]
                    self._edges[post_id] = dict(keep)
            if recruit > 0.0:
                self._inhibition[post_id] = min(
                    1.0,
                    self._inhibition.get(post_id, 0.0)
                    + self.config.inhibition_recruitment * recruit,
                )

    def _adjust_edge_strength(
        self,
        post_id: int,
        pre_id: int,
        *,
        add: float,
        multiplier: float,
    ) -> float:
        if isinstance(self._edges, CompactEdgeStore):
            return self._edges.adjust_strength(
                post_id,
                pre_id,
                add=add,
                multiplier=multiplier,
                step=self.step,
                min_strength=self.config.min_edge_strength,
            )
        incoming = self._edges.get(int(post_id))
        if not incoming or int(pre_id) not in incoming:
            return 0.0
        edge = incoming[int(pre_id)]
        old = float(edge[0])
        new = min(1.0, max(0.0, old * float(multiplier) + float(add)))
        if new < self.config.min_edge_strength:
            new = 0.0
        edge[0] = new
        edge[1] = float(self.step)
        return new - old

    def _select_component_events(
        self,
        ids: list[int],
        vals: list[float],
        *,
        offset: int,
    ) -> tuple[list[int], list[float]]:
        cap = max(1, int(self.config.max_events_per_component))
        if not self.config.width_expansion_enabled:
            return self._select_component_events_legacy(ids, vals, cap)

        paired = list(zip(ids, vals))
        scored = [
            self._event_selection_features(offset + local_id, local_id, rate)
            for local_id, rate in paired
        ]
        quotas = self._selection_quotas(cap)
        selected: list[tuple[int, float]] = []
        selected_ids: set[int] = set()

        def add_ranked(kind: str, count: int) -> None:
            if count <= 0 or len(selected) >= cap:
                return
            candidates = [item for item in scored if item["local_id"] not in selected_ids]
            if not candidates:
                return
            if kind == "cold":
                candidates.sort(
                    key=lambda x: (
                        x["is_cold"],
                        x["novelty_bonus"],
                        x["score"],
                        -x["local_id"],
                    ),
                    reverse=True,
                )
            elif kind == "assoc":
                candidates.sort(
                    key=lambda x: (
                        x["assoc_strength"],
                        x["score"],
                        x["rate"],
                    ),
                    reverse=True,
                )
            elif kind == "explore":
                candidates.sort(
                    key=lambda x: (
                        x["novelty_bonus"] + 0.5 * x["recency_bonus"],
                        x["score"],
                        -x["local_id"],
                    ),
                    reverse=True,
                )
            else:
                candidates.sort(
                    key=lambda x: (
                        x["score"],
                        x["specialist_evidence"],
                        x["rate"],
                    ),
                    reverse=True,
                )
            for item in candidates[:count]:
                selected.append((int(item["local_id"]), float(item["rate"])))
                selected_ids.add(int(item["local_id"]))
                self.last_stats[f"selected_{kind}"] += 1.0
                if len(selected) >= cap:
                    break

        add_ranked("specialist", quotas["specialist"])
        add_ranked("cold", quotas["cold"])
        add_ranked("assoc", quotas["assoc"])
        add_ranked("explore", quotas["explore"])
        add_ranked("specialist", cap - len(selected))

        selected.sort(key=lambda x: x[0])
        return [idx for idx, _ in selected], [val for _, val in selected]

    def _select_component_events_legacy(
        self,
        ids: list[int],
        vals: list[float],
        cap: int,
    ) -> tuple[list[int], list[float]]:
        top_count = max(1, min(cap, int(round(cap * self.config.event_selection_top_fraction))))
        paired = list(zip(ids, vals))
        paired.sort(key=lambda x: x[1], reverse=True)
        selected = paired[:top_count]
        selected_ids = {idx for idx, _ in selected}
        remaining = [(idx, val) for idx, val in zip(ids, vals) if idx not in selected_ids]
        diverse_count = cap - len(selected)
        if diverse_count > 0 and remaining:
            stride = max(1, len(remaining) // diverse_count)
            start = self.step % stride
            for idx in range(start, len(remaining), stride):
                selected.append(remaining[idx])
                if len(selected) >= cap:
                    break
        selected.sort(key=lambda x: x[0])
        return [idx for idx, _ in selected], [val for _, val in selected]

    def _selection_quotas(self, cap: int) -> dict[str, int]:
        specialist = int(round(cap * self.config.specialist_quota_fraction))
        cold = int(round(cap * self.config.cold_quota_fraction))
        assoc = int(round(cap * self.config.association_quota_fraction))
        explore = cap - specialist - cold - assoc
        if explore < 0:
            explore = 0
        total = specialist + cold + assoc + explore
        if total < cap:
            specialist += cap - total
        elif total > cap:
            specialist = max(0, specialist - (total - cap))
        return {
            "specialist": max(0, specialist),
            "cold": max(0, cold),
            "assoc": max(0, assoc),
            "explore": max(0, explore),
        }

    def _event_selection_features(
        self,
        gid: int,
        local_id: int,
        rate: float,
    ) -> dict[str, float | int | bool]:
        column_key = self._column_key(gid, local_id)
        usage = self._selection_usage.get(gid, 0.0)
        column_usage = self._column_usage.get(column_key, 0.0)
        assoc_strength = max(
            self._edge_support.get(gid, 0.0),
            self._association_drive.get(gid, 0.0),
            self._assembly_drive.get(gid, 0.0),
        )
        rate_evidence = min(
            1.0,
            max(0.0, rate) / max(1e-6, self.config.specialist_rate_threshold),
        )
        assoc_evidence = min(
            1.0,
            assoc_strength / max(1e-6, self.config.specialist_assoc_threshold),
        )
        specialist_evidence = max(rate_evidence, assoc_evidence)
        novelty = max(0.0, 1.0 - column_usage)
        novelty_bonus = self.config.max_novelty_bonus * novelty
        specialist_bonus = self.config.max_specialist_bonus * specialist_evidence
        fatigue = self._fatigue.get(gid, 0.0)
        fatigue_discount = 1.0 - self.config.fatigue_specialist_discount * specialist_evidence
        fatigue_discount = min(1.0, max(0.0, fatigue_discount))
        fatigue_penalty = self.config.max_fatigue_penalty * fatigue * fatigue_discount
        hot_excess = max(0.0, column_usage - self.config.hot_column_threshold)
        hot_penalty = self.config.max_hot_column_penalty * hot_excess * (1.0 - specialist_evidence)
        last_selected = self._last_selected_step.get(gid, -10_000)
        recency_bonus = min(1.0, max(0.0, (self.step - last_selected) / 256.0))
        score = (
            float(rate)
            + specialist_bonus
            + novelty_bonus
            + 0.01 * recency_bonus
            - fatigue_penalty
            - hot_penalty
        )
        self.last_stats["fatigue_penalty_max"] = max(
            self.last_stats.get("fatigue_penalty_max", 0.0),
            float(fatigue_penalty),
        )
        self.last_stats["novelty_bonus_max"] = max(
            self.last_stats.get("novelty_bonus_max", 0.0),
            float(novelty_bonus),
        )
        self.last_stats["specialist_bonus_max"] = max(
            self.last_stats.get("specialist_bonus_max", 0.0),
            float(specialist_bonus),
        )
        return {
            "local_id": int(local_id),
            "rate": float(rate),
            "score": float(score),
            "usage": float(usage),
            "column_usage": float(column_usage),
            "assoc_strength": float(assoc_strength),
            "specialist_evidence": float(specialist_evidence),
            "novelty_bonus": float(novelty_bonus),
            "recency_bonus": float(recency_bonus),
            "is_cold": column_usage <= self.config.cold_column_threshold,
        }

    def _record_selection_usage(self, offset: int, ids: list[int]) -> None:
        if not self.config.width_expansion_enabled:
            return
        increment = 1.0 / max(1.0, float(self.config.max_events_per_component))
        for local_id in ids:
            gid = offset + local_id
            column_key = self._column_key(gid, local_id)
            self._selection_usage[gid] = min(1.0, self._selection_usage.get(gid, 0.0) + increment)
            self._column_usage[column_key] = min(
                1.0,
                self._column_usage.get(column_key, 0.0) + increment,
            )
            self._last_selected_step[gid] = self.step

    def _decay_state(self) -> None:
        if isinstance(self._fatigue, DenseFloatState):
            self._fatigue.decay(self.config.fatigue_decay, 1e-4)
            self._inhibition.decay(self.config.inhibition_decay, 1e-4)
            return
        self._fatigue = {
            k: v * self.config.fatigue_decay
            for k, v in self._fatigue.items()
            if v * self.config.fatigue_decay > 1e-4
        }
        self._inhibition = {
            k: v * self.config.inhibition_decay
            for k, v in self._inhibition.items()
            if v * self.config.inhibition_decay > 1e-4
        }

    def _decay_width_state(self) -> None:
        if not self.config.width_expansion_enabled:
            return
        if isinstance(self._selection_usage, DenseFloatState):
            self._selection_usage.decay(self.config.usage_decay, 1e-5)
        else:
            self._selection_usage = {
                k: v * self.config.usage_decay
                for k, v in self._selection_usage.items()
                if v * self.config.usage_decay > 1e-5
            }
        self._column_usage = {
            k: v * self.config.column_usage_decay
            for k, v in self._column_usage.items()
            if v * self.config.column_usage_decay > 1e-5
        }

    def _decay_assemblies(self) -> None:
        if not self.config.dynamic_assemblies_enabled:
            self._assembly_drive.clear()
            return
        strength_decay = self.config.assembly_decay
        member_decay = self.config.membership_decay
        min_floor = max(0, int(self.config.min_assemblies_per_component))
        per_component_count = {
            key: sum(1 for aid in assembly_ids if aid in self._assemblies)
            for key, assembly_ids in self._component_assemblies.items()
        }
        alive: dict[int, dict] = {}
        for aid, assembly in self._assemblies.items():
            key = assembly.get("key")
            strength = float(assembly.get("strength", 0.0)) * strength_decay
            members = {
                gid: weight * member_decay
                for gid, weight in assembly.get("members", {}).items()
                if weight * member_decay > 1e-4
            }
            if (
                isinstance(key, tuple)
                and per_component_count.get(key, 0) <= min_floor
                and members
            ):
                strength = max(strength, self.config.assembly_min_strength * 0.5)
            if strength > 1e-4 and members:
                assembly["strength"] = strength
                assembly["members"] = members
                alive[aid] = assembly
        removed = set(self._assemblies) - set(alive)
        self.last_stats["assembly_expired"] += float(len(removed))
        self._assemblies = alive
        if removed:
            for key, assembly_ids in list(self._component_assemblies.items()):
                kept = [aid for aid in assembly_ids if aid in self._assemblies]
                if kept:
                    self._component_assemblies[key] = kept
                else:
                    self._component_assemblies.pop(key, None)
        self._rebuild_neuron_memberships()

    def _decay_edges(self) -> None:
        if not self._edges:
            self._edge_support.clear()
            self._outgoing.clear()
            return
        if isinstance(self._edges, CompactEdgeStore):
            self._edges.decay_all(self.config.edge_decay, self.config.min_edge_strength)
            self._rebuild_edge_support()
            return
        decayed_edges: dict[int, dict[int, list[float]]] = {}
        for post_id, incoming in self._edges.items():
            kept: dict[int, list[float]] = {}
            for pre_id, edge in incoming.items():
                strength = edge[0] * self.config.edge_decay
                if strength >= self.config.min_edge_strength:
                    kept[pre_id] = [strength, edge[1], edge[2]]
            if kept:
                decayed_edges[post_id] = kept
        self._edges = decayed_edges
        self._rebuild_edge_support()

    def _rebuild_edge_support(self) -> None:
        support = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        outgoing: dict[int, list[tuple[int, float]]] | dict[int, dict[int, float]] = {}
        strengths = []
        if isinstance(self._edges, CompactEdgeStore):
            totals: dict[int, float] = {}
            for post_id, pre_id, strength, _last_seen, _dt in self._edges.iter_edges():
                totals[post_id] = totals.get(post_id, 0.0) + strength
                strengths.append(strength)
                outgoing.setdefault(pre_id, []).append((post_id, strength))
            for post_id, total in totals.items():
                support[post_id] = min(1.0, total)
        else:
            for post_id, incoming in self._edges.items():
                total = 0.0
                for pre_id, edge in incoming.items():
                    strength = float(edge[0])
                    total += strength
                    strengths.append(strength)
                    outgoing.setdefault(pre_id, {})[post_id] = strength
                if total > 0.0:
                    support[post_id] = min(1.0, total)
        self._edge_support = support
        self._outgoing = outgoing
        self.last_stats["edge_strength_max"] = max(strengths, default=0.0)
        self.last_stats["edge_strength_mean"] = (
            sum(strengths) / len(strengths) if strengths else 0.0
        )

    def _update_dynamic_assemblies(
        self,
        snapshot: dict[tuple[int, str], list[tuple[int, float]]],
    ) -> None:
        if not self.config.dynamic_assemblies_enabled:
            return
        active_count = 0
        for key, events in snapshot.items():
            if not events:
                continue
            active = sorted(events, key=lambda item: item[1], reverse=True)
            active = active[: max(1, int(self.config.assembly_size_target))]
            active_map = {gid: rate for gid, rate in active}
            matches = self._matching_assemblies(key, active_map)
            component_count = sum(
                1 for aid in self._component_assemblies.get(key, []) if aid in self._assemblies
            )
            min_floor = max(0, int(self.config.min_assemblies_per_component))
            target_floor = max(min_floor, int(self.config.target_assemblies_per_component))
            create_threshold = max(
                self.config.assembly_match_threshold,
                self.config.assembly_create_overlap_threshold,
            )
            if matches:
                best_overlap = matches[0][1]
                update_limit = (
                    1
                    if best_overlap < create_threshold
                    else max(1, int(self.config.max_active_assemblies_per_component))
                )
                for aid, overlap in matches[:update_limit]:
                    self._update_assembly(aid, active_map, overlap=overlap)
                    active_count += 1
                    self.last_stats["assembly_matched"] += 1.0
                    self.last_stats["assembly_overlap_max"] = max(
                        self.last_stats.get("assembly_overlap_max", 0.0),
                        overlap,
                    )
                should_create = (
                    best_overlap < create_threshold
                    or (component_count < min_floor and best_overlap < create_threshold)
                    or (component_count < target_floor and best_overlap < create_threshold)
                )
                if should_create:
                    aid = self._create_assembly(key, active_map)
                    if aid is not None:
                        active_count += 1
                        self.last_stats["assembly_weak_new"] += 1.0
            else:
                aid = self._create_assembly(key, active_map)
                if aid is not None:
                    active_count += 1
            self._prune_component_assemblies(key)
        self.last_stats["active_assemblies"] = float(active_count)
        self._rebuild_neuron_memberships()

    def _matching_assemblies(
        self,
        key: tuple[int, str],
        active_map: dict[int, float],
    ) -> list[tuple[int, float]]:
        matches: list[tuple[int, float]] = []
        for aid in self._component_assemblies.get(key, []):
            assembly = self._assemblies.get(aid)
            if assembly is None:
                continue
            overlap = self._assembly_overlap(assembly.get("members", {}), active_map)
            if overlap >= self.config.assembly_match_threshold:
                matches.append((aid, overlap))
        matches.sort(key=lambda item: item[1], reverse=True)
        return matches

    @staticmethod
    def _assembly_overlap(
        members: dict[int, float],
        active_map: dict[int, float],
    ) -> float:
        if not members or not active_map:
            return 0.0
        shared = 0.0
        total = 0.0
        for gid, weight in members.items():
            total += max(0.0, float(weight))
            if gid in active_map:
                shared += min(max(0.0, float(weight)), max(0.0, float(active_map[gid])))
        total += sum(
            max(0.0, float(rate))
            for gid, rate in active_map.items()
            if gid not in members
        )
        return shared / max(1e-6, total)

    def _create_assembly(
        self,
        key: tuple[int, str],
        active_map: dict[int, float],
    ) -> int | None:
        if not active_map:
            return None
        aid = self._next_assembly_id
        self._next_assembly_id += 1
        strength = min(
            1.0,
            max(
                self.config.assembly_min_strength,
                sum(active_map.values()) / max(1, len(active_map)),
            ),
        )
        if self._compact_storage:
            self._assemblies[aid] = CompactAssembly(key, active_map, strength, float(self.step))
        else:
            self._assemblies[aid] = {
                "key": key,
                "members": dict(active_map),
                "strength": strength,
                "last_seen": float(self.step),
            }
        self._component_assemblies.setdefault(key, []).append(aid)
        self.last_stats["assembly_created"] += 1.0
        return aid

    def _update_assembly(
        self,
        aid: int,
        active_map: dict[int, float],
        *,
        overlap: float,
    ) -> None:
        assembly = self._assemblies.get(aid)
        if assembly is None:
            return
        members = {
            gid: weight * self.config.membership_decay
            for gid, weight in assembly.get("members", {}).items()
        }
        for gid, rate in active_map.items():
            members[gid] = min(1.0, members.get(gid, 0.0) + 0.15 * max(0.0, rate))
        target = max(1, int(self.config.assembly_size_target))
        member_cap = max(
            target,
            int(round(target * max(1.0, self.config.assembly_member_cap_multiplier))),
        )
        if len(members) > member_cap:
            keep = sorted(members.items(), key=lambda item: item[1], reverse=True)[:member_cap]
            members = dict(keep)
        activity = sum(active_map.values()) / max(1, len(active_map))
        assembly["members"] = members
        assembly["strength"] = min(
            1.0,
            float(assembly.get("strength", 0.0)) * self.config.assembly_decay
            + self.config.assembly_drive_gain * activity * max(0.25, overlap),
        )
        assembly["last_seen"] = float(self.step)

    def _prune_component_assemblies(self, key: tuple[int, str]) -> None:
        limit = max(1, int(self.config.max_assemblies_per_component))
        assembly_ids = self._component_assemblies.get(key, [])
        if len(assembly_ids) <= limit:
            return
        ranked = sorted(
            assembly_ids,
            key=lambda aid: (
                float(self._assemblies.get(aid, {}).get("strength", 0.0)),
                float(self._assemblies.get(aid, {}).get("last_seen", 0.0)),
            ),
            reverse=True,
        )
        keep = set(ranked[:limit])
        pruned = 0
        for aid in assembly_ids:
            if aid not in keep:
                self._assemblies.pop(aid, None)
                pruned += 1
        self._component_assemblies[key] = ranked[:limit]
        self.last_stats["assembly_pruned"] += float(pruned)

    def _rebuild_neuron_memberships(self) -> None:
        memberships: dict[int, dict[int, float]] = {}
        for aid, assembly in self._assemblies.items():
            strength = float(assembly.get("strength", 0.0))
            for gid, weight in assembly.get("members", {}).items():
                memberships.setdefault(gid, {})[aid] = min(1.0, weight * strength)
        limit = max(1, int(self.config.max_memberships_per_neuron))
        for gid, links in list(memberships.items()):
            if len(links) > limit:
                keep = sorted(links.items(), key=lambda item: item[1], reverse=True)[:limit]
                memberships[gid] = dict(keep)
        self._neuron_memberships = memberships

    def _rebuild_association_drive(
        self,
        snapshot: dict[tuple[int, str], list[tuple[int, float]]],
    ) -> None:
        drive = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        for events in snapshot.values():
            for pre_id, pre_rate in events:
                outgoing = self._outgoing.get(pre_id, [] if self._compact_storage else {})
                edge_items = outgoing if self._compact_storage else outgoing.items()
                for post_id, strength in edge_items:
                    if post_id == pre_id:
                        continue
                    drive[post_id] = min(1.0, drive.get(post_id, 0.0) + pre_rate * strength)
        self._association_drive = drive
        vals = list(drive.values())
        self.last_stats["association_drive_max"] = max(vals, default=0.0)
        self.last_stats["association_drive_mean"] = (
            sum(vals) / len(vals) if vals else 0.0
        )

    def _rebuild_assembly_drive(
        self,
        snapshot: dict[tuple[int, str], list[tuple[int, float]]],
    ) -> None:
        if not self.config.dynamic_assemblies_enabled:
            self._assembly_drive.clear()
            return
        drive = DenseFloatState(self.n_neurons) if self._compact_storage else {}
        for key, events in snapshot.items():
            if not events:
                continue
            event_map = dict(events)
            for aid in self._component_assemblies.get(key, []):
                assembly = self._assemblies.get(aid)
                if assembly is None:
                    continue
                members = assembly.get("members", {})
                overlap = self._assembly_overlap(members, event_map)
                if overlap <= 0.0:
                    continue
                strength = float(assembly.get("strength", 0.0))
                credit = min(1.0, overlap * strength * self.config.assembly_drive_gain)
                for gid, weight in members.items():
                    if gid in event_map:
                        continue
                    drive[gid] = min(1.0, drive.get(gid, 0.0) + credit * weight)
        self._assembly_drive = drive
        vals = list(drive.values())
        self.last_stats["assembly_drive_max"] = max(vals, default=0.0)
        self.last_stats["assembly_drive_mean"] = sum(vals) / len(vals) if vals else 0.0

    def _refresh_assembly_stats(self) -> None:
        self.last_stats["assembly_count"] = float(len(self._assemblies))
        self.last_stats["assembly_memberships"] = float(
            sum(len(v) for v in self._neuron_memberships.values())
        )
        counts = [
            sum(1 for aid in assembly_ids if aid in self._assemblies)
            for assembly_ids in self._component_assemblies.values()
        ]
        self.last_stats["assembly_per_component_min"] = float(min(counts, default=0))
        self.last_stats["assembly_per_component_max"] = float(max(counts, default=0))

    def _refresh_control_cache(self) -> None:
        self._control_cache.clear()
        dtype = mx.bfloat16 if self.config.control_dtype == "bfloat16" else mx.float32
        fatigue_max = max(self._fatigue.values(), default=0.0)
        inhibition_max = max(self._inhibition.values(), default=0.0)
        bias_max = 0.0
        relief_max = 0.0
        scale_min = 1.0
        scale_max = 1.0
        for layer_idx in range(self.n_layers):
            for component in ("att", "ffn"):
                offset = self.component_offset(layer_idx, component)
                bias = [0.0] * self.dim
                scale = [1.0] * self.dim
                for local_id in range(self.dim):
                    gid = offset + local_id
                    base_pressure = self._fatigue.get(gid, 0.0) + self._inhibition.get(gid, 0.0)
                    assembly_support = max(
                        self._neuron_memberships.get(gid, {}).values(),
                        default=0.0,
                    )
                    edge_gain = (
                        1.0
                        + self.config.edge_control_gain * self._edge_support.get(gid, 0.0)
                        + self.config.assembly_control_gain * assembly_support
                    )
                    pressure = base_pressure * edge_gain
                    association = max(
                        self._association_drive.get(gid, 0.0),
                        self._assembly_drive.get(gid, 0.0),
                    )
                    association_relief = min(
                        self.config.max_association_relief,
                        self.config.association_drive_gain * association,
                    )
                    if pressure <= 0.0 and association_relief <= 0.0:
                        continue
                    bias_cap = self.config.max_threshold_bias
                    if self.config.width_expansion_enabled:
                        bias_cap = min(bias_cap, self.config.expansion_threshold_bias_cap)
                    b = min(
                        bias_cap,
                        pressure * self.config.threshold_gain,
                    ) - association_relief
                    b = max(-self.config.max_association_relief, b)
                    base_scale = max(
                        self.config.residual_floor,
                        1.0 / (1.0 + self.config.residual_gain * pressure),
                    )
                    s = min(
                        self.config.residual_ceiling,
                        base_scale * (1.0 + self.config.residual_boost_gain * association),
                    )
                    bias[local_id] = b
                    scale[local_id] = s
                    bias_max = max(bias_max, b)
                    relief_max = max(relief_max, -b)
                    scale_min = min(scale_min, s)
                    scale_max = max(scale_max, s)
                self._control_cache[(layer_idx, component)] = (
                    mx.array(bias, dtype=dtype),
                    mx.array(scale, dtype=dtype),
                )
        self.last_stats["fatigue_max"] = float(fatigue_max)
        self.last_stats["inhibition_max"] = float(inhibition_max)
        self.last_stats["threshold_bias_max"] = float(bias_max)
        self.last_stats["threshold_relief_max"] = float(relief_max)
        self.last_stats["residual_scale_min"] = float(scale_min)
        self.last_stats["residual_scale_max"] = float(scale_max)

    def _column_key(self, gid: int, local_id: int) -> tuple[int, int]:
        component_base = gid - local_id
        column = local_id // max(1, int(self.config.column_size))
        return (component_base, column)

    @staticmethod
    def _nonzero_indices(mask: mx.array) -> mx.array:
        n = mask.shape[0]
        indices = mx.arange(n, dtype=mx.int32)
        bool_mask = mask.astype(mx.bool_)
        tagged = mx.where(bool_mask, indices, mx.array(n, dtype=mx.int32))
        sorted_tagged = mx.sort(tagged)
        n_active = mx.sum(bool_mask.astype(mx.int32))
        mx.eval(n_active)
        count = n_active.item()
        if count == 0:
            return mx.array([], dtype=mx.int32)
        result = sorted_tagged[:count]
        mx.eval(result)
        return result

    @staticmethod
    def _to_int_list(values: mx.array) -> list[int]:
        if hasattr(values, "tolist"):
            return [int(v) for v in values.tolist()]
        return [int(values[i].item()) for i in range(values.size)]

    @staticmethod
    def _to_float_list(values: mx.array) -> list[float]:
        if hasattr(values, "tolist"):
            return [float(v) for v in values.tolist()]
        return [float(values[i].item()) for i in range(values.size)]
