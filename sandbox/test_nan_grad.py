import mlx.core as mx
import sys, gc
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student
from spike_llm.train.losses import distill_loss
import mlx.nn as nn
import mlx.optimizers as optim

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())

c_input = mx.random.randint(0, 50277, (256,))
c_target = mx.random.randint(0, 50277, (256,))
c_teacher = mx.random.normal((256, 50277)).astype(mx.bfloat16)

student.reset_state()

def train_step(model, ci, ct, cteacher):
    logits = model(ci)
    return distill_loss(logits, cteacher, ct)

loss_and_grad = nn.value_and_grad(student, train_step)

loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
mx.eval(loss, grads)

print(f"Loss: {loss.item()}")
print(f"Loss is NaN: {mx.isnan(loss).item()}")

# Check gradients for NaN
nan_count = 0
total_count = 0
for name, g in nn.utils.tree_flatten(grads):
    total_count += 1
    has_nan = mx.any(mx.isnan(g)).item()
    has_inf = mx.any(mx.isinf(g)).item()
    if has_nan or has_inf:
        nan_count += 1
        print(f"  NaN/Inf GRAD: {name} shape={g.shape} dtype={g.dtype} "
              f"nan={has_nan} inf={has_inf} "
              f"min={mx.min(g).item():.6f} max={mx.max(g).item():.6f}")

print(f"\nGrad NaN summary: {nan_count}/{total_count} params have NaN/Inf gradients")

if nan_count == 0:
    # If grads are clean, test optimizer update
    optimizer = optim.Adafactor()
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state)
    
    # Check weights after update
    wnan = 0
    for name, w in nn.utils.tree_flatten(student.parameters()):
        if mx.any(mx.isnan(w)).item():
            wnan += 1
            print(f"  NaN WEIGHT after update: {name}")
    print(f"Weights NaN after optimizer: {wnan}/{total_count}")
    
    # Step 2
    student.reset_state()
    loss2, grads2 = loss_and_grad(student, c_input, c_target, c_teacher)
    mx.eval(loss2)
    print(f"\nStep 2 loss: {loss2.item()}")
