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
from mlx.utils import tree_map
student.update(tree_map(lambda x: mx.array(x), student.parameters()))
mx.eval(student.parameters())
gc.collect()
if hasattr(mx, "clear_cache"):
    mx.clear_cache()

teacher_weights, teacher_cfg = load_teacher(config)

loss_and_grad = nn.value_and_grad(student, lambda m, ci, ct, cteacher: distill_loss(m(ci), cteacher, ct))

print("Before loop peak:", mx.get_active_memory() / 1e9, "GB")

chunk = mx.random.randint(0, 50277, (129,))
student.reset_state()

teacher_logits = compute_teacher_logits_for_chunk(
    chunk, teacher_weights, 18, 768, 50277,
)
gc.collect()

ctx_len = 128
chunk_size = 32
input_ids = chunk[:-1]
target_ids = chunk[1:]

for c_start in range(0, ctx_len, chunk_size):
    c_end = min(c_start + chunk_size, ctx_len)
    c_input = input_ids[c_start:c_end]
    c_target = target_ids[c_start:c_end]
    c_teacher = teacher_logits[c_start:c_end]

    loss, grads = loss_and_grad(student, c_input, c_target, c_teacher)
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss)

    del loss, grads
    student.eval_and_detach_state()
    gc.collect()
    
    print(f"After chunk {c_start}:", mx.get_active_memory() / 1e9, "GB")
    
if hasattr(mx.metal, "get_peak_memory"):
    print("Peak memory:", mx.metal.get_peak_memory() / 1e9, "GB")

