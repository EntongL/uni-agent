import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr,
                            total,
                            BN: tl.constexpr, BP: tl.constexpr):
    # one program per row (b, c); loop tiles over H*W with fixed grid
    pid = tl.program_id(0)
    base = pid * total

    # first pass: accurate fp32 pairwise (2D) reduction of sum(y^2)
    ss = tl.zeros((), dtype=tl.float32)
    for s in range(0, total, BN * BP):
        r = s // BP + tl.arange(0, BN)
        c = (s % BP) + tl.arange(0, BP)
        x = tl.load(x_ptr + base + r[:, None] * total + c[None, :],
                    mask=(r[:, None] < total), other=0.0)
        w = tl.load(w_ptr)
        y = tl.where(x > 0, x, x * w)
        ss += tl.sum(tl.sum(y * y, axis=0), axis=1)

    inv = tl.rsqrt(ss + 1e-12)

    # second pass: prelu then normalize
    for s in range(0, total, BN * BP):
        r = s // BP + tl.arange(0, BN)
        c = (s % BP) + tl.arange(0, BP)
        x = tl.load(x_ptr + base + r[:, None] * total + c[None, :],
                    mask=(r[:, None] < total), other=0.0)
        w = tl.load(w_ptr)
        y = tl.where(x > 0, x, x * w)
        out = y * inv
        tl.store(out_ptr + base + r[:, None] * total + c[None, :], out,
                 mask=(r[:, None] < total))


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
        BP = 64
        BN = triton.next_power_of_2(triton.cdiv(total, BP))
        _prelu_normalize_kernel[(n_rows,)](
            x, self.weight, out, total, BN=BN, BP=BP)
        return out
