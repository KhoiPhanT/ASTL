import mlx.core as mx
import sys
import gc

sys.path.append("..")
from spike_llm.train.distill import load_config, create_student, compute_teacher_logits_for_chunk
from spike_llm.train.losses import distill_loss
import mlx.optimizers as optim
import mlx.nn as nn

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())
gc.collect()

print("Peak after init:", mx.get_peak_memory() / 1e9, "GB")
mx.metal.clear_cache()

c_input = mx.random.randint(0, 50277, (32,))
c_target = mx.random.randint(0, 50277, (32,))
c_teacher = mx.random.normal((32, 50277)).astype(mx.bfloat16)

def train_step_chunk(model, chunk_input, chunk_target, chunk_teacher):
    student_logits = model(chunk_input)
    return distill_loss(student_logits, chunk_teacher, chunk_target)

loss_and_grad = nn.value_and_grad(student, train_step_chunk)

loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
print("Peak after loss_and_grad (unevaluated):", mx.get_peak_memory() / 1e9, "GB")

mx.eval(loss, grads)
print("Peak after eval grads:", mx.get_peak_memory() / 1e9, "GB")

optimizer = optim.Adafactor()
optimizer.update(student, grads)
print("Peak after optimizer (unevaluated):", mx.get_peak_memory() / 1e9, "GB")

mx.eval(student.parameters(), optimizer.state)
print("Peak after eval params:", mx.get_peak_memory() / 1e9, "GB")

