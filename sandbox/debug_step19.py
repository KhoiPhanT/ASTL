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
    
    if step == 19:
        print("\n=== STEP 19 DETAILED DIAGNOSIS ===")
        # Run forward pass manually to trace NaN or huge values
        x_seq = student.emb(input_ids).astype(mx.bfloat16)
        mx.eval(x_seq)
        print(f"Emb: min={mx.min(x_seq).item():.4f}, max={mx.max(x_seq).item():.4f}")
        
        for i in range(student.n_layer):
            block = student.blocks[i]
            state = student._ensure_state()
            si = 5 * i
            
            # LN1
            x_ln1 = block.ln1(x_seq)
            mx.eval(x_ln1)
            print(f"Layer {i} LN1: min={mx.min(x_ln1).item():.4f}, max={mx.max(x_ln1).item():.4f}")
            
            # Time-Mix
            att_out, new_att_prev, new_aa, new_bb, new_pp = student._time_mix_forward_sequence(
                x_ln1, block.att,
                state[si + 1], state[si + 2], state[si + 3], state[si + 4]
            )
            mx.eval(att_out, new_att_prev, new_aa, new_bb, new_pp)
            print(f"Layer {i} Time-Mix Out: min={mx.min(att_out).item():.4f}, max={mx.max(att_out).item():.4f}")
            print(f"Layer {i} new_aa: min={mx.min(new_aa).item():.4f}, max={mx.max(new_aa).item():.4f}")
            print(f"Layer {i} new_bb: min={mx.min(new_bb).item():.4f}, max={mx.max(new_bb).item():.4f}")
            print(f"Layer {i} new_pp: min={mx.min(new_pp).item():.4f}, max={mx.max(new_pp).item():.4f}")
            
            # ALIF Att
            spike_att = student._alif_att[i].forward_sequence(att_out)
            mx.eval(spike_att)
            print(f"Layer {i} Spike Att: sum={mx.sum(spike_att).item()}, mean={mx.mean(spike_att).item():.4f}")
            
            att_out = student._ei_mask(spike_att)
            x_seq = x_seq + att_out
            
            # LN2
            x_ln2 = block.ln2(x_seq)
            mx.eval(x_ln2)
            
            # Channel-Mix
            ffn_out, new_ffn_prev = student._channel_mix_forward_sequence(
                x_ln2, block.ffn, state[si + 0]
            )
            mx.eval(ffn_out, new_ffn_prev)
            print(f"Layer {i} Ffn Out: min={mx.min(ffn_out).item():.4f}, max={mx.max(ffn_out).item():.4f}")
            
            # ALIF FFN
            spike_ffn = student._alif_ffn[i].forward_sequence(ffn_out)
            mx.eval(spike_ffn)
            print(f"Layer {i} Spike Ffn: sum={mx.sum(spike_ffn).item()}, mean={mx.mean(spike_ffn).item():.4f}")
            
            ffn_out = student._ei_mask(spike_ffn)
            x_seq = x_seq + ffn_out
            
            state[si + 0] = new_ffn_prev
            state[si + 1] = new_att_prev
            state[si + 2] = new_aa
            state[si + 3] = new_bb
            state[si + 4] = new_pp
            
        logits = student.head(student.ln_out(x_seq))
        mx.eval(logits)
        print(f"Student logits: min={mx.min(logits).item():.4f}, max={mx.max(logits).item():.4f}")
        
        # Distill loss components
        s_logits = logits.astype(mx.float32)
        t_logits = teacher_logits.astype(mx.float32)
        soft_teacher = mx.softmax(t_logits / 4.0, axis=-1)
        soft_student = mx.softmax(s_logits / 4.0, axis=-1)
        log_soft_student = mx.log(soft_student + 1e-8)
        
        print(f"soft_teacher: min={mx.min(soft_teacher).item():.8f}, max={mx.max(soft_teacher).item():.8f}")
        print(f"soft_student: min={mx.min(soft_student).item():.8f}, max={mx.max(soft_student).item():.8f}")
        print(f"log_soft_student: min={mx.min(log_soft_student).item():.8f}, max={mx.max(log_soft_student).item():.8f}")
        
        kl = -mx.sum(soft_teacher * log_soft_student) / 256
        print(f"KL: {kl.item():.4f}")
        
        log_probs = mx.log(mx.softmax(s_logits, axis=-1) + 1e-8)
        ce = -mx.mean(mx.take_along_axis(log_probs, target_ids.reshape(256, 1), axis=1))
        print(f"CE: {ce.item():.4f}")
        break

    loss, grads = loss_and_grad(student, input_ids, target_ids, teacher_logits)
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)
    print(f"Step {step:02d} | Loss: {loss.item():.4f}")
    del loss, grads
    student.eval_and_detach_state()
    gc.collect()
