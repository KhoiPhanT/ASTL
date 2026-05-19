"""Patch SpikeGPT model_run cho CPU / CUDA / MPS (tham khảo RWKV ChatRWKV #65: mps fp32)."""

from __future__ import annotations

import gc
import types
from typing import Any

import torch


def resolve_run_device(requested: str) -> str:
    """Chuẩn hóa run_device; fallback CPU nếu MPS không khả dụng."""
    dev = (requested or "cpu").lower()
    if dev == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("run_device=mps nhưng torch.backends.mps.is_available() == False")
        if not getattr(torch.backends.mps, "is_built", lambda: True)():
            raise RuntimeError("PyTorch build không có MPS")
    if dev not in ("cpu", "cuda", "mps"):
        raise ValueError(f"run_device không hỗ trợ: {dev!r} (cpu | cuda | mps)")
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("run_device=cuda nhưng không có CUDA")
    return dev


def empty_device_cache(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def to_run_device(tensor: torch.Tensor, device: str) -> torch.Tensor:
    if device == "cuda":
        return tensor.cuda()
    if device == "mps":
        return tensor.to("mps")
    return tensor


def _should_skip_weight(path: str) -> bool:
    # Giống model_run: emb.weight giữ CPU khi accel
    return path == "emb.weight" or path.endswith(".emb.weight")


def _move_tree(obj: Any, device: str, path: str = "") -> None:
    if isinstance(obj, torch.Tensor):
        return
    if isinstance(obj, types.SimpleNamespace):
        for name, val in list(vars(obj).items()):
            child_path = f"{path}.{name}" if path else name
            if isinstance(val, torch.Tensor):
                if device in ("cuda", "mps") and not _should_skip_weight(child_path):
                    setattr(obj, name, val.to(device))
            else:
                _move_tree(val, device, child_path)
    elif isinstance(obj, dict):
        for key, val in list(obj.items()):
            child_path = f"{path}.{key}" if path else str(key)
            if isinstance(val, torch.Tensor):
                if device in ("cuda", "mps") and not _should_skip_weight(child_path):
                    obj[key] = val.to(device)
            else:
                _move_tree(val, device, child_path)


def apply_model_run_device_patch(model_run: Any) -> None:
    """Monkeypatch RWKV_RNN để hỗ trợ mps (không sửa file upstream)."""
    if getattr(model_run, "_sandbox_device_patch", False):
        return

    cls = model_run.RWKV_RNN
    orig_init = cls.__init__
    orig_forward = cls.forward

    def patched_init(self, args):  # noqa: ANN001
        requested = resolve_run_device(getattr(args, "RUN_DEVICE", "cpu"))
        load_as = "cpu" if requested == "mps" else requested
        args.RUN_DEVICE = load_as
        orig_init(self, args)
        self.RUN_DEVICE = requested
        args.RUN_DEVICE = requested
        if requested == "mps":
            _move_tree(self.w, "mps")
            sample = self.w.blocks[0].att.key.weight
            print(
                f"\n✓ MPS active — blocks/head on {sample.device}; "
                f"emb.weight giữ CPU (giống upstream CUDA).\n"
            )
        empty_device_cache(requested)

    def patched_forward(self, ctx, state, mem1, mem2, preprocess_only=False):  # noqa: ANN001
        import torch.nn.functional as F
        from src.spikingjelly.clock_driven import neuron

        with torch.no_grad():
            w = self.w
            args = self.args
            dev = self.RUN_DEVICE

            if self.args.vocab_size == 77:
                from src.spikingjelly.clock_driven.surrogate import ATan

                x = ATan()(w.emb.weight[ctx[-1]])
            else:
                x = w.emb.weight[ctx[-1]]
            if dev in ("cuda", "mps"):
                x = to_run_device(x, dev)

            try:
                pos_emb = w.pos_emb[len(ctx) - 1]
                x = x + pos_emb
            except Exception:
                pass

            if state is None:
                state = torch.zeros(args.n_layer * 5, args.n_embd, device=dev)
                mem1 = []
                mem2 = []
                for i in range(args.n_layer):
                    state[5 * i + 4] -= 1e30
                    mem1.append(neuron.LIFNode())
                    mem2.append(neuron.LIFNode())
                for m in mem1 + mem2:
                    m.to(dev)

            for i in range(args.n_layer):
                if i == 0:
                    x = self.LN(x, w.blocks[i].ln0)

                ww = w.blocks[i].att
                att = self.SA(
                    self.LN(x, w.blocks[i].ln1),
                    state,
                    i,
                    ww.time_mix_k,
                    ww.time_mix_v,
                    ww.time_mix_r,
                    ww.time_first,
                    ww.time_decay,
                    ww.key.weight,
                    ww.value.weight,
                    ww.receptance.weight,
                    ww.output.weight,
                    mem1,
                )
                x = x + att
                ww = w.blocks[i].ffn
                ffn = self.FF(
                    self.LN(x, w.blocks[i].ln2),
                    state,
                    i,
                    ww.time_mix_k,
                    ww.time_mix_r,
                    ww.key.weight,
                    ww.value.weight,
                    ww.receptance.weight,
                    mem2,
                )
                x = x + ffn
                if (i + 1) % model_run.RWKV_RESCALE_LAYER == 0:
                    x = x / 2

            if preprocess_only:
                return state, mem1, mem2

            x = self.LN(x, w.ln_out)
            x = w.head.weight @ x
            return x.float(), state, mem1, mem2

    cls.__init__ = patched_init
    cls.forward = patched_forward
    model_run._sandbox_device_patch = True
