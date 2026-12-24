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
    divisor,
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

    # select the right source for this channel (masked loads, other=0.0)
    in0 = c < C1
    in1 = (c >= C1) & (c < C12)
    in2 = c >= C12

    v0 = tl.load(x_ptr + c * HW + s, mask=mask & in0, other=0.0) / divisor
    v1 = tl.load(t1_ptr + (c - C1) * HW + s, mask=mask & in1, other=0.0)
    v2 = tl.load(t2_ptr + (c - C12) * HW + s, mask=mask & in2, other=0.0)

    val = tl.where(in0, v0, tl.where(in1, v1, v2))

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
        divisor = float(self.divisor)
        HW = H * W

        out = torch.empty((B, C3, H, W), dtype=x.dtype, device=x.device)

        TILE = 2048
        per_img = C3 * HW
        per = triton.cdiv(per_img, TILE)
        grid = (B * per,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            divisor,
            C1, C12, C3, HW,
            TILE=TILE,
        )
        return out
