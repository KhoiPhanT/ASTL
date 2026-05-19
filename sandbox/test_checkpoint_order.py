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
c_input = mx.array([[1.0]*10, [2.0]*10, [3.0]*10])

def fwd(m, x_seq):
    m._state = mx.zeros((10,))
    ckpt = mx.checkpoint(m)
    outs = []
    for t in range(3):
        outs.append(ckpt(x_seq[t]))
        
    m.saved_state = mx.array(m._state)
    return mx.stack(outs).sum()

loss_and_grad = nn.value_and_grad(model, fwd)
loss, grads = loss_and_grad(model, c_input)
mx.eval(loss, grads)

print("Saved state:", model.saved_state[0].item())
print("Corrupted state:", model._state[0].item())

