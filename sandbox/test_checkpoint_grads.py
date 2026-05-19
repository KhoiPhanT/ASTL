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
model2 = MyRNN()

c_input = mx.array([[1.0]*10, [2.0]*10, [3.0]*10])

def fwd_ckpt(m, x_seq):
    m._state = mx.zeros((10,))
    ckpt = mx.checkpoint(m)
    outs = []
    for t in range(3):
        outs.append(ckpt(x_seq[t]))
    return mx.stack(outs).sum()

def fwd_no_ckpt(m, x_seq):
    m._state = mx.zeros((10,))
    outs = []
    for t in range(3):
        outs.append(m(x_seq[t]))
    return mx.stack(outs).sum()

loss1, grads1 = nn.value_and_grad(model, fwd_ckpt)(model, c_input)
loss2, grads2 = nn.value_and_grad(model2, fwd_no_ckpt)(model2, c_input)
mx.eval(loss1, grads1, loss2, grads2)

print("Loss eq:", mx.allclose(loss1, loss2).item())
print("Grad eq:", mx.allclose(grads1["w"]["weight"], grads2["w"]["weight"]).item())
print("Grad1:", grads1["w"]["weight"].mean().item())
print("Grad2:", grads2["w"]["weight"].mean().item())
