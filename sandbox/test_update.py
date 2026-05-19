import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

model = nn.Linear(10, 10)
old_w = model.weight

model.update(tree_map(lambda x: mx.array(x), model.parameters()))

print(model.weight is old_w)

