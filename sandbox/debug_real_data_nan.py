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

# Load real dataset
max_length = config["model"]["ctx_len"] + 1
train_chunks = load_wikitext2("train", max_length, config["data"]["tokenizer"])

def train_step(model, ci, ct, cteacher):
    logits = model(ci)
    return distill_loss(logits, cteacher, ct)

loss_and_grad = nn.value_and_grad(student, train_step)

print("\n=== Starting Real Data Nan Diagnostics ===")
student.reset_state()

for step in range(1, 30):
    chunk = train_chunks[step]
    input_ids = chunk[:-1]
    target_ids = chunk[1:]
    
    teacher_logits = compute_teacher_logits_for_chunk(
        chunk, teacher_weights, teacher_cfg["n_layer"], teacher_cfg["n_embd"], config["model"]["vocab_size"]
    )
    
    # Run forward pass first and inspect logits & activations
    student_logits = student(input_ids)
    mx.eval(student_logits)
    
    # Inspect ALIF spiking rates and v/rho states
    print(f"\n--- STEP {step} FORWARD INSPECTION ---")
    for i in range(student.n_layer):
        att_v = student._alif_att[i].v
        att_rho = student._alif_att[i].rho
        ffn_v = student._alif_ffn[i].v
        ffn_rho = student._alif_ffn[i].rho
        
        # Spikes: we can evaluate spikes by running forward_sequence on a dummy to see if it works
        # or we can check the state variables v and rho
        print(f"Layer {i} Att Neuron v: min={mx.min(att_v).item():.4f}, max={mx.max(att_v).item():.4f}, has_nan={mx.any(mx.isnan(att_v)).item()}")
        print(f"Layer {i} Att Neuron rho: min={mx.min(att_rho).item():.4f}, max={mx.max(att_rho).item():.4f}, has_nan={mx.any(mx.isnan(att_rho)).item()}")
        print(f"Layer {i} Ffn Neuron v: min={mx.min(ffn_v).item():.4f}, max={mx.max(ffn_v).item():.4f}, has_nan={mx.any(mx.isnan(ffn_v)).item()}")
        print(f"Layer {i} Ffn Neuron rho: min={mx.min(ffn_rho).item():.4f}, max={mx.max(ffn_rho).item():.4f}, has_nan={mx.any(mx.isnan(ffn_rho)).item()}")
        
    loss, grads = loss_and_grad(student, input_ids, target_ids, teacher_logits)
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)
    
    print(f"Step {step:02d} | Loss: {loss.item():.4f}")
    
    if mx.isnan(loss).item():
        print(">>> Loss is NaN! Terminating and printing NaN sources.")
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

