import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

model = nn.Linear(10, 10)
model.set_dtype(mx.bfloat16)

opt = optim.Adafactor()
loss_and_grad = nn.value_and_grad(model, lambda m, x: m(x).sum())
loss, grads = loss_and_grad(model, mx.ones((10,), dtype=mx.bfloat16))
opt.update(model, grads)

for k, v in nn.utils.tree_flatten(opt.state):
    print(k, v.shape, v.dtype)

