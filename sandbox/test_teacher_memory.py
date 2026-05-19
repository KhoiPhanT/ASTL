import mlx.core as mx
import sys
import gc

sys.path.append("..")
from spike_llm.train.distill import load_config, compute_teacher_logits_for_chunk, load_teacher
import mlx.nn as nn

config = load_config("../configs/train/distill_poc.yaml")
config["teacher"]["weights"] = "../sandbox/weights/SpikeGPT-216M.pth"
teacher_weights, teacher_cfg = load_teacher(config)

chunk = mx.random.randint(0, 50277, (129,))

print("Before teacher:", mx.get_active_memory() / 1e9, "GB")

teacher_logits = compute_teacher_logits_for_chunk(
    chunk, teacher_weights, 18, 768, 50277,
)
gc.collect()

print("After teacher:", mx.get_active_memory() / 1e9, "GB")

