import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import gc

model = nn.Linear(10000, 10000)
model.set_dtype(mx.bfloat16)

opt = optim.Adafactor()
loss_and_grad = nn.value_and_grad(model, lambda m, x: m(x).sum())
loss, grads = loss_and_grad(model, mx.ones((10000,), dtype=mx.bfloat16))

opt.update(model, grads)
mx.eval(model.parameters(), opt.state)

mem_total = 0
for k, v in nn.utils.tree_flatten(opt.state):
    print(k, v.shape, v.dtype, v.nbytes / 1e9, "GB")
    mem_total += v.nbytes / 1e9
print("Total opt state:", mem_total, "GB")

