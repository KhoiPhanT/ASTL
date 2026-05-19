import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import gc

model = nn.Linear(10000, 10000)
# Create model directly in bfloat16 to avoid the lazy graph issue!
# Wait, MLX nn.Linear doesn't take dtype.
model.update(mx.utils.tree_map(lambda x: mx.random.normal(x.shape, dtype=mx.bfloat16), model.parameters()))
mx.eval(model.parameters())

print("Init:", mx.get_active_memory() / 1e9, "GB")

opt = optim.Adafactor()
loss_and_grad = nn.value_and_grad(model, lambda m, x: m(x).sum())
loss, grads = loss_and_grad(model, mx.ones((10000,), dtype=mx.bfloat16))

opt.update(model, grads)
mx.eval(model.parameters(), opt.state)

del loss, grads
gc.collect()
print("After update and del grads:", mx.get_active_memory() / 1e9, "GB")

