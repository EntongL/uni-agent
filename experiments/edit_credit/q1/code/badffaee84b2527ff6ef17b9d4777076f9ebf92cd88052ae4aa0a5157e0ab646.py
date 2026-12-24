import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, N, H, W, NP, ICHUNK: tl.constexpr):
    pid = tl.program_id(0)
    n_per_prog = tl.cdiv(N, NP)
    i0 = pid * n_per_prog
    i1 = tl.minimum(i0 + n_per_prog, N)
    offs_i = tl.arange(0, ICHUNK)
    offs_k = tl.arange(0, 1)
    HW = H * W
    for it in tl.range(i0, i1):
        i = it - i0
        ib = offs_i + it
        ibc = tl.where(ib < N, ib, 0)
        base = x_ptr + ibc * HW + offs_k
        c0 = tl.load(base)
        c1 = tl.load(base + HW)
        c2 = tl.load(base + 2 * HW)
        prod = c0 * c1 * c2
        o = tl.load(other_ptr + offs_k).to(tl.int64)
        r = (prod.to(tl.int64) ^ o).to(tl.float32)
        tl.store(out_ptr + ibc * HW + offs_k, r)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self.H = input_shape[2]
        self.W = input_shape[3]

    def forward(self, x):
        C = x.shape[1]
        H = self.H
        W = self.W
        N = x.shape[0] * H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=torch.float32)
        NP = 256
        n_per_prog = triton.cdiv(N, NP)
        ICHUNK = min(n_per_prog, 16)
        _prod_xor_kernel[(NP,)](x, self.other, out, N, H, W, NP, ICHUNK=ICHUNK)
        return out
