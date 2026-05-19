import mlx.core as mx
import gc

x = mx.ones((10000, 10000), dtype=mx.bfloat16)

print("Init:", mx.get_active_memory() / 1e9, "GB")

for i in range(100):
    x = x + 1.0
    mx.eval(x)
    x = mx.stop_gradient(x)

gc.collect()
print("After loop:", mx.get_active_memory() / 1e9, "GB")

