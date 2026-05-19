import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import gc

model = nn.Linear(10000, 10000)
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())

opt = optim.Adafactor()
loss_and_grad = nn.value_and_grad(model, lambda m, x: m(x).sum())
loss, grads = loss_and_grad(model, mx.ones((10000,), dtype=mx.bfloat16))

opt.update(model, grads)
mx.eval(model.parameters(), opt.state)
print("After update:", mx.get_active_memory() / 1e9, "GB")

from mlx.utils import tree_map
model.update(tree_map(lambda x: mx.array(x), model.parameters()))
opt.state = tree_map(lambda x: mx.array(x), opt.state)
mx.eval(model.parameters(), opt.state)
gc.collect()

print("After detach:", mx.get_active_memory() / 1e9, "GB")

