import mlx.core as mx
import sys
import gc

sys.path.append("..")
from spike_llm.train.distill import load_config, create_student
from spike_llm.train.losses import distill_loss
import mlx.optimizers as optim
import mlx.nn as nn

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
optimizer = optim.Adafactor()
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())
gc.collect()

c_input = mx.random.randint(0, 50277, (128,))
c_target = mx.random.randint(0, 50277, (128,))
c_teacher = mx.random.normal((128, 50277)).astype(mx.bfloat16)

def train_step_chunk(model, chunk_input, chunk_target, chunk_teacher):
    student_logits = model(chunk_input)
    return distill_loss(student_logits, chunk_teacher, chunk_target)

loss_and_grad = nn.value_and_grad(student, train_step_chunk)
loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
optimizer.update(student, grads)
mx.eval(student.parameters(), optimizer.state, loss)

print("Peak for chunk=128:", mx.metal.get_peak_memory() / 1e9, "GB")

