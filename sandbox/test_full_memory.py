import mlx.core as mx
import yaml
import sys
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student, load_checkpoint
import mlx.optimizers as optim
import gc

def print_mem(step_name):
    print(f"{step_name}: {mx.get_active_memory() / 1e9:.2f} GB")

config = load_config("../configs/train/distill_poc.yaml")
print_mem("Start")

student = create_student(config)
mx.eval(student.parameters())
print_mem("After create_student")

optimizer = optim.Adafactor()

ckpt_dir = "../" + config["train"]["checkpoint_dir"]
resume_info = load_checkpoint(student, optimizer, ckpt_dir, "latest")
mx.eval(student.parameters())
print_mem("After load_checkpoint")

student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())
print_mem("After set_dtype")

from mlx.utils import tree_map
student.update(tree_map(lambda x: mx.array(x), student.parameters()))
mx.eval(student.parameters())
gc.collect()
print_mem("After detach and gc")

