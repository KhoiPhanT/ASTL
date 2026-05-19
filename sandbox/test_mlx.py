import mlx.core as mx

x = mx.ones((2,), dtype=mx.bfloat16)
y = mx.ones((2,), dtype=mx.float32)

try:
    z = x + y
    print("Success:", z.dtype)
except Exception as e:
    print("Error:", e)

