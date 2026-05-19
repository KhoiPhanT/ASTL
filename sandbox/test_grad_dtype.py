import mlx.core as mx

w = mx.random.normal((6144, 6144)).astype(mx.bfloat16)
x = mx.random.normal((32, 6144)).astype(mx.bfloat16)

def loss_fn(w, x):
    y = mx.matmul(x, w)
    y_f32 = y.astype(mx.float32)
    return y_f32.sum()

loss_and_grad = mx.value_and_grad(loss_fn)
loss, grad = loss_and_grad(w, x)

print(f"Weight dtype: {w.dtype}")
print(f"Gradient dtype: {grad.dtype}")
