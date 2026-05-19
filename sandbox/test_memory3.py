import mlx.core as mx
import mlx.nn as nn
import mlx.utils as utils
import gc

model = nn.Linear(10000, 10000)
mx.eval(model.parameters())
print("After model:", mx.get_active_memory() / 1e9, "GB")

model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())

# Detach the lazy graph by updating parameters with stopped gradients or just assigning new arrays
model.update(utils.tree_map(lambda x: mx.array(x), model.parameters()))

mx.eval(model.parameters())
gc.collect()

print("After detach:", mx.get_active_memory() / 1e9, "GB")

