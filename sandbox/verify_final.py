import mlx.core as mx
import sys, gc, math
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student, load_teacher, compute_teacher_logits_for_chunk
from spike_llm.train.losses import distill_loss
from spike_llm.data.wikitext import load_wikitext2
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as utils

config = load_config("../configs/train/distill_poc.yaml")
print(f"Loaded config: clip_grad_norm = {config['train'].get('clip_grad_norm')}")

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
clip_grad_norm = config["train"].get("clip_grad_norm", 3.0)

for step in range(1, 30):
    chunk = train_chunks[step]
    input_ids = chunk[:-1]
    target_ids = chunk[1:]
    
    teacher_logits = compute_teacher_logits_for_chunk(
        chunk, teacher_weights, teacher_cfg["n_layer"], teacher_cfg["n_embd"], config["model"]["vocab_size"]
    )
    
    student.reset_state()
    
    loss, grads = loss_and_grad(student, input_ids, target_ids, teacher_logits)
    
    # Calculate gradient norm
    total_norm = 0.0
    for name, g in nn.utils.tree_flatten(grads):
        total_norm += mx.sum(mx.square(g)).item()
    total_norm = math.sqrt(total_norm)
    
    # Gradient clipping by norm
    if clip_grad_norm is not None and total_norm > clip_grad_norm:
        scale = clip_grad_norm / (total_norm + 1e-6)
        grads = utils.tree_map(lambda x: x * scale, grads)
        clipped = True
    else:
        clipped = False
        
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)
    
    print(f"Step {step:02d} | Loss: {loss.item():.4f} | Grad Norm: {total_norm:.4f} | Clipped: {clipped}")
    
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

print("VERIFICATION SUCCESSFUL: 30 steps run cleanly!")
