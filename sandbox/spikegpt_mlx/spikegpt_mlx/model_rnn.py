"""SpikeGPT RWKV_RNN — MLX port (mirror model_run.forward)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx

from spikegpt_mlx.lif import LIFNodeMLX
from spikegpt_mlx.rwkv_rnn_ops import channel_mix_ff, layer_norm, time_mix_sa
from spikegpt_mlx.weights import infer_n_layer, load_weights_mlx, wget


@dataclass
class SpikeGPTConfig:
    n_layer: int = 18
    n_embd: int = 768
    ctx_len: int = 1024
    vocab_size: int = 50277
    rwkv_rescale_layer: int = 6
    float_mode: str = "fp32"


@dataclass
class RNNForwardResult:
    logits: mx.array
    state: list[mx.array]
    mem_att: list[LIFNodeMLX]
    mem_ffn: list[LIFNodeMLX]
    hiddens: list[mx.array] = field(default_factory=list)


class SpikeGPT_RNN_MLX:
    def __init__(
        self,
        weights: dict[str, mx.array],
        config: SpikeGPTConfig,
    ) -> None:
        self.w = weights
        self.config = config
        if config.n_layer != infer_n_layer(weights):
            raise ValueError(
                f"n_layer config {config.n_layer} != checkpoint {infer_n_layer(weights)}"
            )

    @classmethod
    def from_weights_file(
        cls,
        path: Path | str,
        config: SpikeGPTConfig,
        *,
        apply_refine: bool = True,
    ) -> SpikeGPT_RNN_MLX:
        weights = load_weights_mlx(
            Path(path),
            apply_refine=apply_refine,
            float_mode=config.float_mode,
            rwkv_rescale_layer=config.rwkv_rescale_layer,
        )
        return cls(weights, config)

    def init_state(self) -> tuple[list[mx.array], list[LIFNodeMLX], list[LIFNodeMLX]]:
        n = self.config.n_layer
        d = self.config.n_embd
        state = [mx.zeros((d,)) for _ in range(n * 5)]
        for i in range(n):
            state[5 * i + 4] = state[5 * i + 4] - 1e30
        mem_att = [LIFNodeMLX() for _ in range(n)]
        mem_ffn = [LIFNodeMLX() for _ in range(n)]
        return state, mem_att, mem_ffn

    def forward_token(
        self,
        token_id: int,
        state: list[mx.array] | None,
        mem_att: list[LIFNodeMLX] | None,
        mem_ffn: list[LIFNodeMLX] | None,
        *,
        collect_hiddens: bool = False,
        preprocess_only: bool = False,
    ) -> RNNForwardResult:
        cfg = self.config
        w = self.w
        if state is None:
            state, mem_att, mem_ffn = self.init_state()
        assert mem_att is not None and mem_ffn is not None

        if cfg.vocab_size == 77:
            raise NotImplementedError("Book corpus ATan emb — chưa port cho equiv 216M")

        x = wget(w, "emb.weight")[token_id]

        hiddens: list[mx.array] = []
        for i in range(cfg.n_layer):
            if i == 0:
                ln0_w = wget(w, f"blocks.{i}.ln0.weight")
                ln0_b = wget(w, f"blocks.{i}.ln0.bias")
                x = layer_norm(x, ln0_w, ln0_b)

            ln1_w = wget(w, f"blocks.{i}.ln1.weight")
            ln1_b = wget(w, f"blocks.{i}.ln1.bias")
            att = time_mix_sa(
                layer_norm(x, ln1_w, ln1_b),
                state,
                i,
                w,
                mem_att[i],
                float_mode=cfg.float_mode,
            )
            x = x + att

            ln2_w = wget(w, f"blocks.{i}.ln2.weight")
            ln2_b = wget(w, f"blocks.{i}.ln2.bias")
            ffn = channel_mix_ff(
                layer_norm(x, ln2_w, ln2_b),
                state,
                i,
                w,
                mem_ffn[i],
                float_mode=cfg.float_mode,
            )
            x = x + ffn

            if (i + 1) % cfg.rwkv_rescale_layer == 0:
                x = x / 2.0
            if collect_hiddens:
                hiddens.append(x)

        if preprocess_only:
            return RNNForwardResult(
                logits=mx.array(0.0),
                state=state,
                mem_att=mem_att,
                mem_ffn=mem_ffn,
                hiddens=hiddens,
            )

        ln_out_w = wget(w, "ln_out.weight")
        ln_out_b = wget(w, "ln_out.bias")
        head_w = wget(w, "head.weight")
        x = layer_norm(x, ln_out_w, ln_out_b)
        logits = mx.matmul(head_w, x)
        return RNNForwardResult(
            logits=logits.astype(mx.float32),
            state=state,
            mem_att=mem_att,
            mem_ffn=mem_ffn,
            hiddens=hiddens,
        )

    def forward_context(
        self,
        token_ids: list[int],
        *,
        collect_hiddens: bool = False,
    ) -> RNNForwardResult:
        state, mem_att, mem_ffn = self.init_state()
        last: RNNForwardResult | None = None
        for idx, tid in enumerate(token_ids):
            preprocess_only = idx < len(token_ids) - 1
            last = self.forward_token(
                tid,
                state,
                mem_att,
                mem_ffn,
                collect_hiddens=collect_hiddens and not preprocess_only,
                preprocess_only=preprocess_only,
            )
            state, mem_att, mem_ffn = last.state, last.mem_att, last.mem_ffn
        assert last is not None
        return last
