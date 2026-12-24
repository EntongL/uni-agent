import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr,
                            total,
                            BLOCK_N: tl.constexpr):
    # one program per row (b, c); loop tiles over H*W with fixed grid
    pid = tl.program_id(0)
    base = pid * total

    # first pass: accurate fp32 pairwise (2D) reduction of sum(y^2)
    ss = tl.zeros((), dtype=tl.float32)
    for s in range(0, total, BLOCK_N):
        offs = s + tl.arange(0, BLOCK_N)
        mask = offs < total
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr)
        y = tl.where(x > 0, x, x * w)
        sq = y * y
        acc = tl.sum(tl.sum(sq, axis=1), axis=0)
        ss += acc

    inv = tl.rsqrt(ss + 1e-12)

    # second pass: prelu then normalize
    for s in range(0, total, BLOCK_N):
        offs = s + tl.arange(0, BLOCK_N)
        mask = offs < total
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr)
        y = tl.where(x > 0, x, x * w)
        out = y * inv
        tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = nn.Parameter(torch.full((num_parameters,), float(init), dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        total = H * W
        out = torch.empty_like(x)
        n_rows = B * C
        BLOCK_N = 64
        _prelu_normalize_kernel[(n_rows,)](
            x, self.weight, out, total, BLOCK_N=BLOCK_N)
        return out
