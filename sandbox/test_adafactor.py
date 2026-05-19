import mlx.core as mx
import mlx.optimizers as optim
import gc

w = mx.random.normal((6144, 6144)).astype(mx.bfloat16)
g = mx.random.normal((6144, 6144)).astype(mx.bfloat16)

mx.eval(w, g)
gc.collect()
mx.metal.clear_cache()
base = mx.metal.get_peak_memory() / 1e9

opt = optim.Adafactor()
new_w = opt.apply_gradients({"w": g}, {"w": w})
mx.eval(new_w, opt.state)

peak = mx.metal.get_peak_memory() / 1e9
print(f"Base: {base:.3f} GB, Peak: {peak:.3f} GB, Diff: {peak - base:.3f} GB")
print(f"Weight dtype: {new_w['w'].dtype}")

