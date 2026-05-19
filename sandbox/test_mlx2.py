import mlx.core as mx

x = mx.ones((2,), dtype=mx.bfloat16)
y = x / 2.0
z = x + 1.0

print("x/2 dtype:", y.dtype)
print("x+1 dtype:", z.dtype)

