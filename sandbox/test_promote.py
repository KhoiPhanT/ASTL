import mlx.core as mx

x = mx.ones((10,), dtype=mx.bfloat16)
y = x * 2.0
print(y.dtype)

