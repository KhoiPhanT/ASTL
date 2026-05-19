import mlx.core as mx
import mlx.nn as nn
from spike_llm.train.distill import load_config, create_student
from spike_llm.train.losses import distill_loss
import mlx.optimizers as optim
import gc

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)

student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())
from mlx.utils import tree_map
student.update(tree_map(lambda x: mx.array(x), student.parameters()))
mx.eval(student.parameters())
gc.collect()
if hasattr(mx, "clear_cache"):
    mx.clear_cache()

chunk_size = config["train"].get("tbptt_chunk", 8)
c_input = mx.random.randint(0, 50277, (chunk_size,))
c_target = mx.random.randint(0, 50277, (chunk_size,))
c_teacher = mx.random.uniform(0, 1, (chunk_size, 50277)).astype(mx.bfloat16)

def train_step_chunk(model, chunk_input, chunk_target, chunk_teacher):
    logits_list = []
    for t in range(chunk_input.shape[0]):
        logit = model.forward_token(chunk_input[t])
        logits_list.append(logit)
    student_logits = mx.stack(logits_list)
    return distill_loss(student_logits, chunk_teacher, chunk_target)

loss_and_grad = nn.value_and_grad(student, train_step_chunk)
optimizer = optim.Adafactor()

for step in range(10):
    loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)

    del loss, grads
    student.eval_and_detach_state()
    gc.collect()
    print(f"After step {step}:", mx.get_active_memory() / 1e9, "GB")

