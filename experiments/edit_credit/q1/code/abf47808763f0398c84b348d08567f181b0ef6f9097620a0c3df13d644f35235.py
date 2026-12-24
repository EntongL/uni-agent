import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern_minrow_softmax_v5(x_ptr, t1_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    xv = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    t1v = tl.load(t1_ptr + row * N + cols, mask=mask, other=float('-inf'))
    m = tl.minimum(xv, t1v)
    mx = tl.max(m, axis=0)
    p = tl.exp(m - mx)
    p = tl.where(mask, p, 0.0)
    denom = tl.sum(p, axis=0)
    res = p / denom
    tl.store(out_ptr + row * N + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK_N = triton.next_power_of_2(N)
        _kern_minrow_softmax_v5[(x.shape[0],)](
            x, self.tensor1, out, N, BLOCK_N=BLOCK_N
        )
        return out
