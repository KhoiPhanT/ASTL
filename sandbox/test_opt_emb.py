import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

model = nn.Embedding(50277, 6144)
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())

opt = optim.Adafactor()
loss_and_grad = nn.value_and_grad(model, lambda m, x: m(x).sum())
loss, grads = loss_and_grad(model, mx.array([0, 1, 2]))
opt.update(model, grads)
mx.eval(model.parameters(), opt.state)

mem = 0
for k, v in nn.utils.tree_flatten(opt.state):
    print(k, v.shape, v.dtype, v.nbytes / 1e9, "GB")
    mem += v.nbytes / 1e9
print("Total opt state:", mem, "GB")

