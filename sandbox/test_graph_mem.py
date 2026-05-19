import mlx.core as mx
import mlx.nn as nn
from spike_llm.train.distill import load_config, create_student

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
student.set_dtype(mx.bfloat16)

mx.eval(student.parameters())
from mlx.utils import tree_map
student.update(tree_map(lambda x: mx.array(x), student.parameters()))
mx.eval(student.parameters())

print("Init:", mx.metal.get_peak_memory() / 1e9, "GB")
mx.metal.clear_cache()

c_input = mx.random.randint(0, 50277, (32,))

def fwd(model, chunk_input):
    logits_list = []
    for t in range(chunk_input.shape[0]):
        logit = model.forward_token(chunk_input[t])
        logits_list.append(logit)
    student_logits = mx.stack(logits_list)
    return student_logits.sum()

loss_and_grad = nn.value_and_grad(student, fwd)
loss, grads = loss_and_grad(student, c_input)
mx.eval(loss, grads)

print("Peak after grads:", mx.metal.get_peak_memory() / 1e9, "GB")

