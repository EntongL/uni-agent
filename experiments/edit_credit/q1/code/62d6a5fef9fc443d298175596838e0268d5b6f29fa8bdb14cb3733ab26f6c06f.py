import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     M, S, C,
                     BM: tl.constexpr, BS: tl.constexpr, BC: tl.constexpr,
                     KLOOP: tl.constexpr):
    num_c = C // BC
    pid = tl.program_id(0)
    m0 = pid // num_c
    c0 = pid % num_c

    offs_m = m0 * BM + tl.arange(0, BM)
    offs_s = tl.arange(0, BS)
    offs_c = c0 * BC + tl.arange(0, BC)

    stride_m = S * (C + 1)
    stride_s = C + 1
    xbase = x_ptr + offs_m[:, None, None] * stride_m + offs_c[None, None, :]

    prod = tl.zeros((BM, BS, BC), tl.float32) + 1.0
    for s in tl.range(0, S, KLOOP):
        for kk in tl.static_range(KLOOP):
            a = tl.load(xbase + (s + kk) * stride_s)
            prod = prod * a

    other = tl.load(other_ptr + offs_c)[None, None, :]
    prod_i = prod.to(tl.int64)
    # bitwise_xor(a, b) == (a + b) - (a | b); use tl.bitwise_or for the OR
    aor = tl.bitwise_or(prod_i, other)
    xor_i = (prod_i + other) - aor
    out_f = xor_i.to(tl.float32)

    obase = out_ptr + offs_m[:, None, None] * (C + 1) + offs_c[None, None, :]
    tl.store(obase, out_f)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        M, S, C, _ = x.shape
        out = torch.empty((M, 1, C, C), device=x.device, dtype=torch.float32)
        BC = 16
        BM = 4
        KLOOP = 8
        while S % KLOOP != 0:
            KLOOP = KLOOP // 2
        BS = S // KLOOP
        num_c = C // BC
        grid = (M * num_c,)
        _prod_xor_kernel[grid](x, self.other, out, M, S, C,
                               BM=BM, BS=BS, BC=BC, KLOOP=KLOOP)
        return out
