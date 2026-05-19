import mlx.core as mx
import sys
import gc

sys.path.append("..")
from spike_llm.train.distill import load_config, create_student, compute_teacher_logits_for_chunk, load_teacher
from spike_llm.train.losses import distill_loss
import mlx.optimizers as optim
import mlx.nn as nn

config = load_config("../configs/train/distill_poc.yaml")
config["teacher"]["weights"] = "../sandbox/weights/SpikeGPT-216M.pth"

student = create_student(config)
optimizer = optim.Adafactor()
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())
gc.collect()

print("Peak after init:", mx.get_peak_memory() / 1e9, "GB")
mx.metal.clear_cache()

teacher_weights, teacher_cfg = load_teacher(config)
chunk = mx.random.randint(0, 50277, (129,))
teacher_logits = compute_teacher_logits_for_chunk(chunk, teacher_weights, 18, 768, 50277)
gc.collect()

def train_step_chunk(model, chunk_input, chunk_target, chunk_teacher):
    ckpt_fwd = mx.checkpoint(model)
    student_logits = ckpt_fwd(chunk_input)
    return distill_loss(student_logits, chunk_teacher, chunk_target)

loss_and_grad = nn.value_and_grad(student, train_step_chunk)

c_input = chunk[:-1][:32]
c_target = chunk[1:][:32]
c_teacher = teacher_logits[:32]

loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
optimizer.update(student, grads)
mx.eval(student.parameters(), optimizer.state, loss)

print("Peak after checkpoint chunk:", mx.get_peak_memory() / 1e9, "GB")

