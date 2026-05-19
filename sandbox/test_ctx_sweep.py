import mlx.core as mx
import sys, gc
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student
from spike_llm.train.losses import distill_loss
import mlx.optimizers as optim
import mlx.nn as nn
import time

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
optimizer = optim.Adafactor()
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())
gc.collect()

base_mem = mx.get_active_memory() / 1e9
print(f"Base model memory: {base_mem:.2f} GB")

def train_step_chunk(model, chunk_input, chunk_target, chunk_teacher):
    student_logits = model(chunk_input)
    return distill_loss(student_logits, chunk_teacher, chunk_target)

loss_and_grad = nn.value_and_grad(student, train_step_chunk)

for ctx in [128, 256, 512, 1024]:
    # Reset state
    student.reset_state()
    gc.collect()
    if hasattr(mx, "clear_cache"): mx.clear_cache()
    
    c_input = mx.random.randint(0, 50277, (ctx,))
    c_target = mx.random.randint(0, 50277, (ctx,))
    # Teacher logits: (ctx, vocab) in bfloat16
    c_teacher = mx.random.normal((ctx, 50277)).astype(mx.bfloat16)
    mx.eval(c_input, c_target, c_teacher)
    
    teacher_mem = ctx * 50277 * 2 / 1e9  # bfloat16 = 2 bytes
    
    t0 = time.time()
    try:
        loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
        optimizer.update(student, grads)
        mx.eval(student.parameters(), optimizer.state, loss)
        dt = time.time() - t0
        
        peak = mx.get_peak_memory() / 1e9
        active = mx.get_active_memory() / 1e9
        print(f"ctx={ctx:4d} | peak={peak:.2f}GB | active={active:.2f}GB | teacher_logits={teacher_mem:.2f}GB | time={dt:.1f}s | tok/s={ctx/dt:.1f}")
        
        del loss, grads
        student.eval_and_detach_state()
        gc.collect()
    except Exception as e:
        print(f"ctx={ctx:4d} | FAILED: {e}")
        break

