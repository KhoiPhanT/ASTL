import mlx.core as mx
import mlx.nn as nn
from spike_llm.train.distill import load_config, create_student

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)

for name, v in nn.utils.tree_flatten(student.parameters()):
    print(f"{name}: {v.shape} ({v.size / 1e6:.1f}M)")
