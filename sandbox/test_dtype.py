import mlx.core as mx
import mlx.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(10, 10)

m = MyModel()
print("Before:", m.l1.weight.dtype)

try:
    m.set_dtype(mx.bfloat16)
    print("After (set_dtype):", m.l1.weight.dtype)
except Exception as e:
    print("No set_dtype!", e)
    # Manual
    m.update(mx.utils.tree_map(lambda x: x.astype(mx.bfloat16), m.parameters()))
    print("After manual:", m.l1.weight.dtype)

