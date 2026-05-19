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

optimizer = optim.Adafactor()

# Use simulated batches
mx.random.seed(42)

def train_step(model, ci, ct, cteacher):
    logits = model(ci)
    return distill_loss(logits, cteacher, ct)

loss_and_grad = nn.value_and_grad(student, train_step)

print("Starting training step simulation...")
for step in range(1, 40):
    c_input = mx.random.randint(0, 50277, (256,))
    c_target = mx.random.randint(0, 50277, (256,))
    c_teacher = mx.random.normal((256, 50277)).astype(mx.bfloat16)
    
    # We don't reset state to mimic persistent state training across chunks
    # (Actually in wikitext, we reset state when moving to a new document, but let's see if persistent state NaNs)
    # Let's not reset state to see if it accumulates instability.
    
    loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)
    
    loss_val = loss.item()
    print(f"Step {step:02d} | Loss: {loss_val:.4f}")
    
    if mx.isnan(loss).item():
        print(">>> Loss is NaN! Terminating to inspect states and grads.")
        # Find which grads or params are NaN
        for name, g in nn.utils.tree_flatten(grads):
            if mx.any(mx.isnan(g)).item():
                print(f"  NaN Gradient: {name} | min={mx.min(g).item()} max={mx.max(g).item()}")
        for name, w in nn.utils.tree_flatten(student.parameters()):
            if mx.any(mx.isnan(w)).item():
                print(f"  NaN Weight: {name} | min={mx.min(w).item()} max={mx.max(w).item()}")
        break
        
    del loss, grads
    student.eval_and_detach_state()
    gc.collect()

