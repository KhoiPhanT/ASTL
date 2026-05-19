import mlx.core as mx
import mlx.nn as nn
import gc

model = nn.Linear(10000, 10000)
mx.eval(model.parameters())
print("After model:", mx.metal.get_active_memory() / 1e9, "GB")

model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())
# Detach the lazy graph by updating parameters with stopped gradients or just assigning new arrays
model.update(mx.utils.tree_map(lambda x: mx.array(x.tolist(), dtype=mx.bfloat16) if x.size < 10 else x, model.parameters()))
# Actually, mx.array(x) creates a copy without graph history
model.update(mx.utils.tree_map(lambda x: mx.array(x), model.parameters()))

mx.eval(model.parameters())
gc.collect()

print("After detach:", mx.metal.get_active_memory() / 1e9, "GB")

