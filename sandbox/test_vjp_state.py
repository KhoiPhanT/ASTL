import mlx.core as mx
import mlx.nn as nn

class MyRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(10, 10, bias=False)
        self.w.weight = mx.ones((10, 10))
        self._state = mx.zeros((10,))
        
    def __call__(self, x):
        out = self.w(x) + self._state
        self._state = out
        return out

model = MyRNN()
c_input = mx.random.normal((3, 10))

def fwd(m, x_seq):
    m._state = mx.zeros((10,))
    ckpt = mx.checkpoint(m)
    outs = []
    for t in range(3):
        outs.append(ckpt(x_seq[t]))
    return mx.stack(outs).sum()

def get_state(m):
    return mx.array(m._state)

def set_state(m, state):
    m._state = mx.array(state)

# 1. Use vjp
_, vjp_fn = mx.vjp(fwd, (model, c_input))

# 2. Extract correct state
correct_state = get_state(model)
print("Correct state:", correct_state)

# 3. Run backward pass
grads = vjp_fn(mx.array(1.0))[0]

# 4. State is now corrupted
print("Corrupted state:", model._state)

# 5. Restore correct state
set_state(model, correct_state)
print("Restored state:", model._state)

