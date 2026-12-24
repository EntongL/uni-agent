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
    HW,          # H * W
    TILE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_s = tl.program_id(1)

    c = pid_bc % C12
    b = pid_bc // C12

    s_offs = pid_s * TILE + tl.arange(0, TILE)
    s_mask = s_offs < HW

    # source offset for each channel region (broadcast over the spatial tile)
    if c < C1:
        src_off = (b * C1 + c) * HW + s_offs
        val = tl.load(x_ptr + src_off, mask=s_mask, other=0.0) / divisor
    elif c < C12:
        src_off = (c - C1) * HW + s_offs
        val = tl.load(t1_ptr + src_off, mask=s_mask, other=0.0)
    else:
        src_off = (c - C12) * HW + s_offs
        val = tl.load(t2_ptr + src_off, mask=s_mask, other=0.0)

    out_off = (pid_bc * HW + s_offs)
    tl.store(out_ptr + out_off, val, mask=s_mask)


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

        TILE = 512
        grid = (B * C3, triton.cdiv(HW, TILE))
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            divisor,
            C1, C12, HW,
            TILE=TILE,
        )
        return out
