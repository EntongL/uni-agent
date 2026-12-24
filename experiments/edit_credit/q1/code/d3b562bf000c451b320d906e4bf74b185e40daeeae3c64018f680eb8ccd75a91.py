import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(
    x_ptr,
    out_ptr,
    C2,  # channels*2 (elements along GLU dim)
    H,  # height
    W,  # width
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    C = C2 // 2
    HW = H * W
    total = C * HW  # output elements for this input

    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        # Decompose flat half-index into (B, C, H, W)
        w = offs % W
        hw = offs // W
        h = hw % H
        bh = hw // H
        c = bh % C
        b = bh // C

        in_idx = b * (C2 * HW) + (2 * c) * HW + h * W + w
        gate_idx = in_idx + HW

        a = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
        g = tl.load(x_ptr + gate_idx, mask=mask, other=0.0)

        sigmoid = 1.0 / (1.0 + tl.exp(-g.to(tl.float32)))
        res = (a * sigmoid).to(out_ptr.dtype.element_ty)

        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        B, C2, H, W = x1.shape
        out = torch.empty((B, C2, H, W), dtype=x1.dtype, device=x1.device)
        if out.numel() == 0:
            return out
        BLOCK = 1024
        grid = (256,)
        _glu_kernel[grid](x1, out, C2, H, W, BLOCK=BLOCK)
        _glu_kernel[grid](x2, out, C2, H, W, BLOCK=BLOCK)
        return out
