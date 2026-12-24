import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator: F.softmax(tanh(x), dim=1).
# Row-wise softmax over dim=1 using the canonical Triton pattern (max-subtracted,
# scalar tl.max / tl.sum reductions). tanh uses the exact exp form
# 2/(1+exp(-2x)) - 1 (no tl.tanh on the Ascend backend). Fixed grid of 256
# programs loops over row tiles via tl.num_programs(0) to stay under the
# 65535 coreDim limit; each program computes its row independently so the
# per-row reduction is unambiguous.
@triton.jit
def _tanh_softmax_kernel(X, Y, R, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, R, nprog):
        base = X + r * N
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float('-inf'))
        t = 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0
        m = tl.max(t)
        e = tl.exp(t - m)
        s = tl.sum(e)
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
