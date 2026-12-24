import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, D0, D1, D2, BLOCK: tl.constexpr):
    # one program per (d0, d2); compute log_softmax along dim=1 (length D1)
    p0 = tl.program_id(0)
    p2 = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < D1
    base = (p0 * D1 + p2)
    ptr = X + base * D2 + offs * D2
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    lse = x_max + tl.log(tl.sum(e, axis=0))
    logsm = x - lse
    t = tl.exp(2.0 * logsm)
    out = (t - 1.0) / (t + 1.0)
    tl.store(ptr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        d0, d1, d2 = x.shape
        BLOCK = triton.next_power_of_2(d1)
        _logsoftmax_tanh_kernel[(d0, d2)](x, out, d0, d1, d2, BLOCK=BLOCK)
        return out
