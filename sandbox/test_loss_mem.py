import mlx.core as mx

def distill_loss(student_logits, teacher_logits, target_ids, alpha=0.5, temperature=2.0):
    s_logits = student_logits.astype(mx.float32)
    t_logits = teacher_logits.astype(mx.float32)
    T_seq = s_logits.shape[0]
    
    soft_teacher = mx.softmax(t_logits / temperature, axis=-1)
    log_soft_student = mx.log(
        mx.softmax(s_logits / temperature, axis=-1) + 1e-8
    )
    kl = -mx.sum(soft_teacher * log_soft_student) / T_seq
    return kl

s_logits = mx.random.normal((32, 50277)).astype(mx.bfloat16)
t_logits = mx.random.normal((32, 50277)).astype(mx.bfloat16)
targets = mx.random.randint(0, 50277, (32,))
mx.eval(s_logits, t_logits, targets)

mx.metal.clear_cache()
base = mx.metal.get_peak_memory() / 1e9

loss_and_grad = mx.value_and_grad(distill_loss)
loss, grads = loss_and_grad(s_logits, t_logits, targets)
mx.eval(loss, grads)

peak = mx.metal.get_peak_memory() / 1e9
print(f"Base: {base:.3f} GB, Peak: {peak:.3f} GB, Diff: {peak - base:.3f} GB")

