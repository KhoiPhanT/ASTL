import mlx.core as mx
import sys, gc, math
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student, load_teacher, compute_teacher_logits_for_chunk
from spike_llm.train.losses import distill_loss
from spike_llm.data.wikitext import load_wikitext2
import mlx.nn as nn
import mlx.optimizers as optim

config = load_config("../configs/train/distill_poc.yaml")
config["teacher"]["weights"] = "../sandbox/weights/SpikeGPT-216M.pth"

student = create_student(config)
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())

teacher_weights, teacher_cfg = load_teacher(config)
optimizer = optim.Adafactor()

max_length = config["model"]["ctx_len"] + 1
train_chunks = load_wikitext2("train", max_length, config["data"]["tokenizer"])

def train_step(model, ci, ct, cteacher):
    logits = model(ci)
    return distill_loss(logits, cteacher, ct)

loss_and_grad = nn.value_and_grad(student, train_step)

student.reset_state()

for step in range(1, 20):
    chunk = train_chunks[step]
    input_ids = chunk[:-1]
    target_ids = chunk[1:]
    
    teacher_logits = compute_teacher_logits_for_chunk(
        chunk, teacher_weights, teacher_cfg["n_layer"], teacher_cfg["n_embd"], config["model"]["vocab_size"]
    )
    
    loss, grads = loss_and_grad(student, input_ids, target_ids, teacher_logits)
    
    # Calculate gradient stats
    max_grad = 0.0
    grad_norms = []
    for name, g in nn.utils.tree_flatten(grads):
        g_max = mx.max(mx.abs(g)).item()
        g_norm = mx.sqrt(mx.sum(mx.square(g))).item()
        grad_norms.append(g_norm)
        if g_max > max_grad:
            max_grad = g_max
            
    avg_norm = sum(grad_norms) / len(grad_norms)
    print(f"Step {step:02d} | Loss: {loss.item():.4f} | Max Grad: {max_grad:.4f} | Avg Grad Norm: {avg_norm:.4f}")
    
    # Check if any weights became NaN after update
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)
    
    has_nan_weight = False
    for name, w in nn.utils.tree_flatten(student.parameters()):
        if mx.any(mx.isnan(w)).item():
            print(f"  >>> WEIGHT {name} BECOME NaN AFTER UPDATE!")
            has_nan_weight = True
            
    if has_nan_weight:
        break
        
    del loss, grads
    student.eval_and_detach_state()
    gc.collect()

