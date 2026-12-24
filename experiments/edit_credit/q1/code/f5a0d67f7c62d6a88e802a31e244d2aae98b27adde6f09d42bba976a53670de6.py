import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    # acos(x) = atan2(sqrt(1 - x^2), x)
    xx = tl.clamp(x, -1.0, 1.0)
    a = tl.math.atan2(tl.sqrt(tl.maximum(0.0, 1.0 - xx * xx)), xx)
    a = tl.where(mask, a, float('-inf'))
    mx = tl.max(a, axis=0)
    e = tl.exp(a - mx)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = tl.log(e / s)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _acos_log_softmax_kernel[(rows,)](
            x, out, N, BLOCK=BLOCK, num_warps=4
        )
        return out
