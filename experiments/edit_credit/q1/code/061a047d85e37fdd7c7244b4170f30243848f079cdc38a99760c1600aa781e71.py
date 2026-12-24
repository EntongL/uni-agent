import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(x_ptr, out_ptr, total, dim, n, BLOCK: tl.constexpr):
    # x is contiguous 4D [i0, dim, n0, n1]; reduce (max) over axis 1 (size `dim`).
    # out[(i0, n0, n1)] = max over axis1 of x[i0, axis1, n0, n1]
    pid = tl.program_id(0)
    i0 = pid // n
    nn = pid % n
    n0 = nn // n1
    n1 = nn % n1
    acc = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for d0 in range(0, dim, BLOCK):
        d_off = d0 + tl.arange(0, BLOCK)
        d_mask = d_off < dim
        idx = ((i0 * dim + d_off) * n) + nn
        vals = tl.load(x_ptr + idx, mask=d_mask, other=float('-inf'))
        acc = tl.maximum(acc, vals)
    tl.store(out_ptr + nn, tl.max(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        a, b, c, d = x.shape
        n = c * d
        out = torch.empty((a, c, d), device=x.device, dtype=x.dtype)
        grid = (a * n,)
        _max_einsum_kernel[grid](x, out, a * b * c * d, b, n, BLOCK=16)
        return out
