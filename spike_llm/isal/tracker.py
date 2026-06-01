"""
ISALTracker — orchestrate GAB + DSL per timestep.

Hooks vào ASTLBlock.forward() để tự động ghi spike output.
Expose sparsity metrics cho Thalamic Gate và Gather-Scatter.

KHÔNG dùng NumPy.

Ref: idea.md §2, plan.md Phase A — A2
"""

from __future__ import annotations

import mlx.core as mx

from spike_llm.isal.gab import GlobalActivationBitset
from spike_llm.isal.dsl import DynamicSpikeList
from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig
from spike_llm.nn.alif import ALIFNeuron


class ISALTracker:
    """
    Orchestrate ISAL tracking qua forward pass.

    Parameters
    ----------
    n_layers : int
        Số lượng blocks.
    dim : int
        Hidden dimension (D) per layer.
    components_per_layer : int
        Số ALIF components per layer (2: att + ffn).
    """

    def __init__(
        self,
        n_layers: int = 6,
        dim: int = 6144,
        components_per_layer: int = 2,
        tcd_config: dict | TCDGraphConfig | None = None,
    ) -> None:
        self.n_layers = n_layers
        self.dim = dim
        self.components_per_layer = components_per_layer

        # Tổng neurons = layers × components × dim
        self.n_neurons = n_layers * components_per_layer * dim

        self.gab = GlobalActivationBitset(self.n_neurons)
        self.dsl = DynamicSpikeList()

        # History: lưu DSL qua thời gian → Phase C TCD-Graph
        self.history: list[mx.array] = []
        if isinstance(tcd_config, TCDGraphConfig):
            self.tcd_config = tcd_config
        else:
            self.tcd_config = TCDGraphConfig.from_dict(tcd_config)
        self.tcd_graph = TCDGraph(
            n_layers=n_layers,
            dim=dim,
            components_per_layer=components_per_layer,
            config=self.tcd_config,
        )

        # Metrics tích lũy
        self._timestep_count: int = 0
        self._sparsity_sum: float = 0.0

        # Lưu trữ tỷ lệ kích hoạt trung bình theo chuỗi (Sequence Mode)
        self.sequence_stats: dict[int, dict[str, list[float]]] = {
            i: {"att": [], "ffn": []} for i in range(self.n_layers)
        }
        # Tạm thời lưu trữ các mảng tensor tượng trưng của step hiện tại (không gây đóng băng compile)
        self.current_step_stats: dict[int, dict[str, mx.array | None]] = {
            i: {"att": None, "ffn": None} for i in range(self.n_layers)
        }
        self.current_step_profiles: dict[int, dict[str, mx.array | None]] = {
            i: {"att": None, "ffn": None} for i in range(self.n_layers)
        }

    def begin_timestep(self) -> None:
        """Gọi trước khi forward 1 token. Reset GAB + DSL."""
        self.gab.clear()
        self.dsl.clear()
        
    def reset_metrics(self) -> None:
        """Gọi khi bắt đầu một chuỗi (sequence) mới để dọn sạch hoàn toàn rác rưởi cũ."""
        self.history.clear()
        # Keep the long-lived TCD graph and its control cache across chunks.
        # reset_metrics() is called before every training sequence, so clearing
        # TCD here would erase the map before it can guide the next chunk.
        self._timestep_count = 0
        self._sparsity_sum = 0.0
        self.gab.clear()
        self.dsl.clear()
        self.sequence_stats = {
            i: {"att": [], "ffn": []} for i in range(self.n_layers)
        }
        self.current_step_stats = {
            i: {"att": None, "ffn": None} for i in range(self.n_layers)
        }
        self.current_step_profiles = {
            i: {"att": None, "ffn": None} for i in range(self.n_layers)
        }

    def _compute_offset(self, layer_idx: int, component: str) -> int:
        """Tính offset cho neuron IDs global."""
        comp_idx = 0 if component == "att" else 1
        return (layer_idx * self.components_per_layer + comp_idx) * self.dim

    def on_layer_spike(
        self,
        layer_idx: int,
        component: str,
        alif: ALIFNeuron,
    ) -> None:
        """
        Hook — gọi từ ASTLBlock.forward() sau mỗi ALIF.

        Parameters
        ----------
        layer_idx : int
            Index của block (0-based).
        component : str
            "att" hoặc "ffn".
        alif : ALIFNeuron
            ALIF neuron instance (đã bắn xung, có state).
        """
        if alif.last_spike is None:
            return

        spike_vector = alif.last_spike.astype(mx.float32)

        offset = self._compute_offset(layer_idx, component)
        self.gab.set_region(offset, spike_vector)
        self.dsl.add_from_spikes(offset, spike_vector)
        detached = mx.stop_gradient(spike_vector)
        self.current_step_stats[layer_idx][component] = mx.mean(detached)
        self.current_step_profiles[layer_idx][component] = detached

    def end_timestep(self) -> None:
        """Gọi sau khi forward xong 1 token. Tính metrics + lưu history."""
        sparsity = self.gab.get_sparsity()

        self._timestep_count += 1
        self._sparsity_sum += sparsity

        # Bỏ qua lưu DSL snapshot (Phase C) để tránh tràn bộ nhớ (Memory Leak).
        # if self.dsl.count > 0:
        #     self.history.append(self.dsl.active_ids)

    def get_sparsity(self) -> float:
        """Sparsity hiện tại (timestep vừa qua)."""
        return self.gab.get_sparsity()

    def get_avg_sparsity(self) -> float:
        """Sparsity trung bình qua tất cả timesteps."""
        if self._timestep_count == 0:
            return 1.0
        return self._sparsity_sum / self._timestep_count

    def get_active_count(self) -> int:
        """Số neurons active hiện tại."""
        return self.gab.get_active_count()

    def get_active_ratio(self) -> float:
        """Tỷ lệ neurons active (1 - sparsity)."""
        return 1.0 - self.get_sparsity()

    def get_layer_sparsity(self, layer_idx: int, component: str) -> float:
        """Sparsity cho 1 component cụ thể (dùng DSL local IDs)."""
        offset = self._compute_offset(layer_idx, component)
        local_ids = self.dsl.get_local_ids(offset, self.dim)
        mx.eval(local_ids)
        active = local_ids.size
        return 1.0 - active / self.dim

    def record_sequence_spikes(self, layer_idx: int, component: str, spike_seq: mx.array) -> None:
        """Lưu tỷ lệ kích hoạt trung bình tượng trưng của chuỗi xung (Không item() để hỗ trợ mx.compile)."""
        detached = mx.stop_gradient(spike_seq.astype(mx.float32))
        self.current_step_stats[layer_idx][component] = mx.mean(detached)
        axis = 0 if spike_seq.ndim == 2 else 1
        self.current_step_profiles[layer_idx][component] = mx.mean(detached, axis=axis)

    def commit_current_step(self) -> tuple[list[mx.array], list[tuple[int, str, str]]]:
        """Tập hợp tất cả các tensor tượng trưng hiện tại của bước chạy để eval đồng bộ ngoài compiled graph."""
        tensors_to_eval = []
        keys = []
        for i in range(self.n_layers):
            for comp in ["att", "ffn"]:
                tensor = self.current_step_stats[i][comp]
                if tensor is not None:
                    tensors_to_eval.append(tensor)
                    keys.append((i, comp, "rate"))
                profile = self.current_step_profiles[i][comp]
                if profile is not None:
                    tensors_to_eval.append(profile)
                    keys.append((i, comp, "profile"))
        return tensors_to_eval, keys

    def append_evaluated_stats(
        self,
        evaluated_values: list[mx.array],
        keys: list[tuple[int, str] | tuple[int, str, str]],
    ) -> None:
        """Đưa các giá trị đã qua eval vào history ở chế độ Eager Mode để hiển thị log."""
        snapshot: dict[tuple[int, str], list[tuple[int, float]]] = {}
        if self.tcd_graph.enabled:
            self.tcd_graph.begin_recording_step()
        for key, t in zip(keys, evaluated_values):
            if len(key) == 2:
                i, comp = key
                kind = "rate"
            else:
                i, comp, kind = key
            if kind == "rate":
                self.sequence_stats[i][comp].append(t.item())
                self.current_step_stats[i][comp] = None
            elif kind == "profile":
                events = self.tcd_graph.record_component_profile(i, comp, t)
                if events:
                    snapshot[(i, comp)] = events
                self.current_step_profiles[i][comp] = None
        if snapshot or self.tcd_graph.enabled:
            self.tcd_graph.update_from_snapshot(snapshot)

    def get_layer_active_ratios(self) -> dict[int, dict[str, float]]:
        """Trả về tỷ lệ kích hoạt trung bình của từng block/phần từ khi reset tới giờ."""
        ratios = {}
        for i in range(self.n_layers):
            ratios[i] = {}
            for comp in ["att", "ffn"]:
                vals = self.sequence_stats[i][comp]
                ratios[i][comp] = sum(vals) / len(vals) if vals else 0.0
        return ratios

    def threshold_bias(self, layer_idx: int, component: str) -> mx.array | None:
        """TCD map threshold bias for a layer/component, if enabled."""
        return self.tcd_graph.threshold_bias(layer_idx, component)

    def residual_scale(self, layer_idx: int, component: str) -> mx.array | None:
        """TCD map residual scale for a layer/component, if enabled."""
        return self.tcd_graph.residual_scale(layer_idx, component)

    def prediction_hint(self, layer_idx: int) -> mx.array | None:
        """TCD association/assembly hint for predictive coding."""
        return self.tcd_graph.prediction_hint(layer_idx)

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
        """Apply outcome valence to the latest TCD eligibility edges."""
        return self.tcd_graph.apply_outcome_credit(
            valence,
            component_valence=component_valence,
            target_valence=target_valence,
            free_valence=free_valence,
            artifact_valence=artifact_valence,
            generic_valence=generic_valence,
            allow_positive=allow_positive,
        )

    def component_eligibility_count(
        self,
        component_valence: dict[tuple[int, str], float] | None,
    ) -> int:
        """Return current TCD component eligibility matches for PC credit audit."""
        return self.tcd_graph.component_eligibility_count(component_valence)

    def get_tcd_stats(self) -> dict[str, float]:
        """Return compact TCD map diagnostics."""
        return self.tcd_graph.stats()

    def get_tcd_state(self) -> dict:
        """Return serializable long-lived TCD graph state."""
        return self.tcd_graph.state_dict()

    def load_tcd_state(self, state: dict) -> bool:
        """Restore TCD graph state; returns False if incompatible."""
        return self.tcd_graph.load_state_dict(state)
