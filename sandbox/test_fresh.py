import mlx.core as mx
from spike_llm.train.distill import create_student, load_config
import mlx.optimizers as optim
import gc

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)

student.set_dtype(mx.bfloat16)

# CRITICAL: Detach the lazy computation graph to actually free the old float32 weights
mx.eval(student.parameters())
from mlx.utils import tree_map
student.update(tree_map(lambda x: mx.array(x), student.parameters()))
mx.eval(student.parameters())
gc.collect()
if hasattr(mx, "clear_cache"):
    mx.clear_cache()

print("Fresh init memory:", mx.get_active_memory() / 1e9, "GB")
