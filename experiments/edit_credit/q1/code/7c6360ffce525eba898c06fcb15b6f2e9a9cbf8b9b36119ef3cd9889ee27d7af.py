import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, R, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, R, nprog):
        base = X + r * N
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float('-inf'))
        ex = tl.exp(2.0 * x)
        xt = (ex - 1.0) / (ex + 1.0)
        m = tl.max(xt, 0)
        e = tl.exp(xt - m)
        s = tl.sum(e, 0)
        out = e / s
        tl.store(Y + r * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = shape[1]
        flat = x.reshape(-1, N)
        R = flat.shape[0]
        out = torch.empty_like(flat)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (256,)
        _tanh_softmax_kernel[grid](flat, out, R, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(shape)
