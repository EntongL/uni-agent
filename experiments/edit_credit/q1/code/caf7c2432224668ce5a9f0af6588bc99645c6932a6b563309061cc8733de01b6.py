import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    div_ptr,     # 0-dim tensor holding the divisor, same dtype as x
    C1,          # channels of x
    C12,         # C1 + C1 (end of tensor1 block)
    C3,          # total channels
    HW,          # H * W
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = C3 * HW
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < total

    s = offs % HW
    c = offs // HW
    div = tl.load(div_ptr)

    # in-bounds scalar index into the correct source, then masked load
    if c < C1:
        src = x_ptr + c * HW + s
        val = tl.load(src, mask=mask, other=0.0) / div
    elif c < C12:
        src = t1_ptr + (c - C1) * HW + s
        val = tl.load(src, mask=mask, other=0.0)
    else:
        src = t2_ptr + (c - C12) * HW + s
        val = tl.load(src, mask=mask, other=0.0)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C1, H, W = x.shape
        C3 = self.channels
        C12 = C1 + (C3 - C1) // 2
        HW = H * W

        div_t = torch.tensor(self.divisor, dtype=x.dtype, device=x.device)
        out = torch.empty((B, C3, H, W), dtype=x.dtype, device=x.device)

        TILE = 1024
        per_img = C3 * HW
        per = triton.cdiv(per_img, TILE)
        grid = (B * per,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out, div_t,
            C1, C12, C3, HW,
            TILE=TILE,
        )
        return out
