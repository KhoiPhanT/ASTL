import mlx.core as mx
import mlx.nn as nn

print("Allocated:", mx.metal.get_active_memory() / 1e9, "GB")

model = nn.Linear(10000, 10000)
mx.eval(model.parameters())
print("After model:", mx.metal.get_active_memory() / 1e9, "GB")

model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())
print("After set_dtype:", mx.metal.get_active_memory() / 1e9, "GB")

