import mlx.core as mx
import mlx.optimizers as optim
import gc

from spike_llm.train.distill import load_config, create_student
import mlx.nn as nn

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
student.set_dtype(mx.bfloat16)

mx.eval(student.parameters())
gc.collect()
if hasattr(mx.metal, "clear_cache"): mx.metal.clear_cache()
elif hasattr(mx, "clear_cache"): mx.clear_cache()

base = mx.metal.get_peak_memory() / 1e9 if hasattr(mx.metal, "get_peak_memory") else mx.get_peak_memory() / 1e9
print(f"Base after init: {base:.3f} GB")

optimizer = optim.Adafactor()

# fake gradients
grads = nn.utils.tree_map(lambda x: mx.zeros_like(x), student.parameters())

optimizer.update(student, grads)
mx.eval(student.parameters(), optimizer.state)

peak = mx.metal.get_peak_memory() / 1e9 if hasattr(mx.metal, "get_peak_memory") else mx.get_peak_memory() / 1e9
print(f"Peak after Adafactor update: {peak:.3f} GB, Diff: {peak - base:.3f} GB")

