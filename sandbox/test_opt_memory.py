import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import gc

model = nn.Linear(10000, 10000)
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())

print("Init:", mx.get_active_memory() / 1e9, "GB")

opt = optim.Adafactor()
loss_and_grad = nn.value_and_grad(model, lambda m, x: m(x).sum())
loss, grads = loss_and_grad(model, mx.ones((10000,), dtype=mx.bfloat16))
print("After grad:", mx.get_active_memory() / 1e9, "GB")

opt.update(model, grads)
mx.eval(model.parameters(), opt.state)
print("After update:", mx.get_active_memory() / 1e9, "GB")
print("Weight dtype:", model.weight.dtype)

