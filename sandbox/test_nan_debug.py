import mlx.core as mx
import sys, gc
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student
from spike_llm.train.losses import distill_loss
import mlx.nn as nn

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())

# Use real-ish input
c_input = mx.random.randint(0, 50277, (256,))
c_target = mx.random.randint(0, 50277, (256,))
c_teacher = mx.random.normal((256, 50277)).astype(mx.bfloat16)

student.reset_state()

# Step 1: Check raw logits
logits = student(c_input)
mx.eval(logits)
print(f"Logits shape: {logits.shape}, dtype: {logits.dtype}")
print(f"Logits has NaN: {mx.any(mx.isnan(logits)).item()}")
print(f"Logits has Inf: {mx.any(mx.isinf(logits)).item()}")
print(f"Logits min: {mx.min(logits).item():.4f}, max: {mx.max(logits).item():.4f}")

# Step 2: Check loss
if not mx.any(mx.isnan(logits)).item():
    loss = distill_loss(logits, c_teacher, c_target)
    mx.eval(loss)
    print(f"Loss: {loss.item()}")
else:
    # Find WHICH layer produces NaN
    print("\n=== Tracing NaN source layer by layer ===")
    student.reset_state()
    x_seq = student.emb(c_input).astype(mx.bfloat16)
    mx.eval(x_seq)
    print(f"After emb: NaN={mx.any(mx.isnan(x_seq)).item()}, min={mx.min(x_seq).item():.4f}, max={mx.max(x_seq).item():.4f}")

    for block_idx in range(student.n_layer):
        x_seq = student._forward_block_sequence(x_seq, block_idx)
        mx.eval(x_seq)
        has_nan = mx.any(mx.isnan(x_seq)).item()
        has_inf = mx.any(mx.isinf(x_seq)).item()
        xmin = mx.min(x_seq).item()
        xmax = mx.max(x_seq).item()
        print(f"After block {block_idx}: NaN={has_nan}, Inf={has_inf}, min={xmin:.4f}, max={xmax:.4f}")
        if has_nan or has_inf:
            print(f"  >>> NaN/Inf FIRST APPEARS at block {block_idx}!")
            break
