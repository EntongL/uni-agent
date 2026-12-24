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
    B,
    C1,          # channels of x
    C12,         # C1 + C1 (end of tensor1 block)
    C3,          # total channels
    H,
    W,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = B * C3 * H * W
    base = pid * TILE
    offs = base + tl.arange(0, TILE)
    mask = offs < total

    w = offs % W
    h = (offs // W) % H
    c = (offs // (W * H)) % C3
    b = offs // (C3 * W * H)

    res = tl.zeros((TILE,), dtype=x_ptr.dtype.element_ty)

    # region 0: x / divisor
    in0 = c < C1
    idx0 = (b * C1 + c) * (H * W) + h * W + w
    res = tl.where(in0, tl.load(x_ptr + idx0, mask=mask & in0) / divisor, res)

    # region 1: tensor1[c - C1]
    in1 = (c >= C1) & (c < C12)
    idx1 = (c - C1) * (H * W) + h * W + w
    res = tl.where(in1, tl.load(t1_ptr + idx1, mask=mask & in1), res)

    # region 2: tensor2[c - C12]
    in2 = c >= C12
    idx2 = (c - C12) * (H * W) + h * W + w
    res = tl.where(in2, tl.load(t2_ptr + idx2, mask=mask & in2), res)

    out_idx = ((b * C3 + c) * H + h) * W + w
    tl.store(out_ptr + out_idx, res, mask=mask)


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

        out = torch.empty((B, C3, H, W), dtype=x.dtype, device=x.device)

        TILE = 1024
        total = B * C3 * H * W
        grid = (triton.cdiv(total, TILE),)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            divisor,
            B, C1, C12, C3, H, W,
            TILE=TILE,
        )
        return out
