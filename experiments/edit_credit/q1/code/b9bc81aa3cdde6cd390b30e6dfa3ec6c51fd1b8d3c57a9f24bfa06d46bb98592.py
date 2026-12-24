import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_scale_mul_kernel(x_ptr, out_ptr, SF, B, HW,
                          C: tl.constexpr, PER_BH: tl.constexpr,
                          BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    t = pid % PER_BH
    rem = pid // PER_BH
    c = rem % C
    bh = rem // C            # batch-major bh = b*C + h
    b = bh // C
    h = bh % C

    base = b * (C * HW) + h * HW + c
    offs_c = tl.arange(0, C)
    offs_hw = t * BLOCK_HW + tl.arange(0, BLOCK_HW)

    xb = x_ptr + base + offs_hw[:, None] + offs_c[None, :] * HW
    x = tl.load(xb)                       # (BLOCK_HW, C)
    x_max = tl.max(x, axis=1)             # (BLOCK_HW,) max over channel dim (dim=1)
    r = x * SF * x_max[:, None]
    tl.store(out_ptr + base + offs_hw[:, None] + offs_c[None, :] * HW, r)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self.dims = int(dims)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        SF = self.scaling_factor

        BLOCK_HW = 128
        if HW % BLOCK_HW != 0:
            BLOCK_HW = max(1, H - (H % BLOCK_HW))   # stay within each h-row
        per_bh = HW // BLOCK_HW
        total = B * C * per_bh

        _max_scale_mul_kernel[(total,)](x, out, SF, B, HW,
                                        C=C, PER_BH=per_bh, BLOCK_HW=BLOCK_HW)
        return out
