import os
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, OUT,
                  N, SPM, SPQ, Q,
                  TOTAL,
                  BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    val = tl.load(X + offs, mask=mask, other=0.0)
    # row-major inclusive prefix sum over the full 4D tensor (single program)
    lin = tl.cumsum(val, 0)
    cur = tl.gather(lin, offs, 0)
    # inclusive cumsum along channel dim (dim=1): flat stride of dim1 == N
    prev_idx = offs - N
    prev_valid = mask & (offs >= N)
    prev = tl.gather(lin, tl.where(prev_valid, prev_idx, 0), 0)
    csum = tl.where(offs >= N, cur - prev, cur)
    # analytic broadcasted meshgrid-stack constant = c + h + w (b is batch, not a meshgrid axis)
    r1 = offs % SPM
    c = r1 // SPQ
    r2 = r1 % SPQ
    h = r2 // Q
    w = r2 % Q
    gsum = c + h + w
    res = csum + gsum.to(tl.float32)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = torch.cumsum(x, self.dim).contiguous()
        shape = list(x.shape)
        M, N, P, Q = shape
        SPQ = P * Q
        SPM = N * P * Q
        total = M * N * P * Q
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(total)
        if BLOCK_SIZE > 131072:
            BLOCK_SIZE = 131072
        _fused_kernel[(1,)](
            x, out,
            N, SPM, SPQ, Q,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
