import mlx.core as mx
import mlx.nn as nn
from spike_llm.train.distill import load_config, create_student

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
student.set_dtype(mx.bfloat16)
student.reset_state()

c_input = mx.random.randint(0, 50277, (32,))
x_seq = student.emb(c_input).astype(mx.bfloat16)

def fwd_seq_time_mix(att, x_seq, state_prev_att, state_aa, state_bb, state_pp):
    # x_seq: (T, D)
    x_prev = mx.concatenate([state_prev_att[None, :], x_seq[:-1, :]], axis=0)
    xk = x_seq * att.time_mix_k + x_prev * (1.0 - att.time_mix_k)
    xv = x_seq * att.time_mix_v + x_prev * (1.0 - att.time_mix_v)
    xr = x_seq * att.time_mix_r + x_prev * (1.0 - att.time_mix_r)
    
    k_seq = att.key(xk)
    v_seq = att.value(xv)
    r_seq = mx.sigmoid(att.receptance(xr))
    
    # WKV Loop (still step-by-step, but only element-wise ops!)
    out_list = []
    aa = state_aa.astype(mx.float32)
    bb = state_bb.astype(mx.float32)
    pp = state_pp.astype(mx.float32)
    
    tf = att.time_first.astype(mx.float32)
    td = att.time_decay.astype(mx.float32)
    
    for t in range(x_seq.shape[0]):
        k_t = k_seq[t].astype(mx.float32)
        v_t = v_seq[t].astype(mx.float32)
        
        ww1 = pp + tf
        p1 = mx.maximum(ww1, k_t)
        e1 = mx.exp(ww1 - p1)
        e2 = mx.exp(k_t - p1)
        
        a = e1 * aa + e2 * v_t
        b = e1 * bb + e2
        wkv = (a / b).astype(mx.bfloat16)
        out_list.append(wkv)
        
        ww2 = pp + td
        p2 = mx.maximum(ww2, k_t)
        e1b = mx.exp(ww2 - p2)
        e2b = mx.exp(k_t - p2)
        aa = e1b * aa + e2b * v_t
        bb = e1b * bb + e2b
        pp = p2
        
    wkv_seq = mx.stack(out_list)
    out_seq = att.output(r_seq * wkv_seq)
    
    return out_seq.sum()

loss_and_grad = nn.value_and_grad(student, fwd_seq_time_mix)
block = student.blocks[0]
state = student._state
loss, grads = loss_and_grad(block.att, x_seq, state[1], state[2], state[3], state[4])
mx.eval(loss, grads)

print("Peak after sequence mode grads:", mx.metal.get_peak_memory() / 1e9, "GB")

