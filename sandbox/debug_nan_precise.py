import mlx.core as mx
import sys, gc, math
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student, load_teacher, compute_teacher_logits_for_chunk
from spike_llm.train.losses import distill_loss
from spike_llm.data.wikitext import load_wikitext2
import mlx.nn as nn
import mlx.optimizers as optim

# Redirect output to file
orig_stdout = sys.stdout
f = open("precise_nan.log", "w", buffering=1)
sys.stdout = f

config = load_config("../configs/train/distill_poc.yaml")
config["teacher"]["weights"] = "../sandbox/weights/SpikeGPT-216M.pth"

student = create_student(config)
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())

teacher_weights, teacher_cfg = load_teacher(config)

# Use Adafactor from config
optimizer = optim.Adafactor()

# Load real dataset
max_length = config["model"]["ctx_len"] + 1
train_chunks = load_wikitext2("train", max_length, config["data"]["tokenizer"])

def train_step(model, ci, ct, cteacher):
    logits = model(ci)
    return distill_loss(logits, cteacher, ct)

loss_and_grad = nn.value_and_grad(student, train_step)

print("\n=== Starting Precise Nan Diagnostics ===", flush=True)
student.reset_state()

for step in range(1, 30):
    chunk = train_chunks[step]
    input_ids = chunk[:-1]
    target_ids = chunk[1:]
    
    teacher_logits = compute_teacher_logits_for_chunk(
        chunk, teacher_weights, teacher_cfg["n_layer"], teacher_cfg["n_embd"], config["model"]["vocab_size"]
    )
    
    # Check states BEFORE forward
    print(f"\n--- STEP {step} BEFORE FORWARD ---", flush=True)
    for i in range(student.n_layer):
        att_v = student._alif_att[i].v
        att_rho = student._alif_att[i].rho
        ffn_v = student._alif_ffn[i].v
        ffn_rho = student._alif_ffn[i].rho
        
        if att_v is not None:
            print(f"Layer {i} Att v: min={mx.min(att_v).item():.4f}, max={mx.max(att_v).item():.4f}", flush=True)
            print(f"Layer {i} Att rho: min={mx.min(att_rho).item():.4f}, max={mx.max(att_rho).item():.4f}", flush=True)
        if ffn_v is not None:
            print(f"Layer {i} Ffn v: min={mx.min(ffn_v).item():.4f}, max={mx.max(ffn_v).item():.4f}", flush=True)
            print(f"Layer {i} Ffn rho: min={mx.min(ffn_rho).item():.4f}, max={mx.max(ffn_rho).item():.4f}", flush=True)

    loss, grads = loss_and_grad(student, input_ids, target_ids, teacher_logits)
    
    # Check grads for NaN BEFORE updating weights
    has_nan_grad = False
    for name, g in nn.utils.tree_flatten(grads):
        if mx.any(mx.isnan(g)).item() or mx.any(mx.isinf(g)).item():
            print(f"  >>> GRAD {name} HAS NaN/Inf BEFORE OPTIMIZER UPDATE!", flush=True)
            has_nan_grad = True
            
    if has_nan_grad:
        print(f">>> Terminating at step {step} due to NaN/Inf gradients!", flush=True)
        break

    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)
    
    print(f"Step {step:02d} | Loss: {loss.item():.4f}", flush=True)
    
    if mx.isnan(loss).item():
        print(">>> Loss is NaN! Terminating.", flush=True)
        break
        
    del loss, grads
    student.eval_and_detach_state()
    gc.collect()

sys.stdout = orig_stdout
f.close()
print("DEBUG COMPLETE")
