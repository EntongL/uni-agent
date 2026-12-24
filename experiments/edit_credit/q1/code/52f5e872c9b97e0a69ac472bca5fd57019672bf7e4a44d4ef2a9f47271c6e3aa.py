import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, B, S, T, NPROG):
    # One program per output element; no intra-block reductions are used, so
    # the kernel is robust regardless of the hardware's reduction lowering.
    pid = tl.program_id(0)
    for i in range(pid, B * S * T, NPROG):
        t = i % T
        r = i // T            # r = b * S + s
        s = r % S
        b = r // S
        base = X + (b * S + s) * T
        # max over the reduction dim (dim=1, size S)
        x_max = tl.zeros((), dtype=tl.float32)
        for j in range(0, S):
            v = tl.load(base + (j - s) * T + t)
            x_max = tl.maximum(x_max, v)
        # sum(exp(x - max)) over the reduction dim
        total = tl.zeros((), dtype=tl.float32)
        for j in range(0, S):
            v = tl.load(base + (j - s) * T + t)
            total = total + tl.exp(v - x_max)
        xv = tl.load(base + t)
        log_softmax = (xv - x_max) - tl.log(total)
        out = tl.math.tanh(log_softmax)
        tl.store(Out + i, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x, device=x.device, dtype=x.dtype)
        B, S, T = x.shape
        _logsoftmax_tanh_kernel[(256,)](
            x, out, B, S, T, 256,
            num_warps=4,
        )
        return out
