import mlx.core as mx
import mlx.nn as nn

class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = mx.ones((10,))
        self.b = nn.Linear(10, 10)

m = MyModule()
print(m.parameters().keys())
