import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    n1,  # total elements in x1
    n2,  # total elements in x2
    out_offset,  # n1 (where x2 results start in output)
    C2,  # channels*2 (elements along GLU dim)
    H,  # height
    W,  # width
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = n1 + n2
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        is_x2 = offs >= n1
        src = tl.where(is_x2, offs - n1, offs)

        # Decompose flat index into (B, C, H, W)
        w = src % W
        hw = src // W
        h = hw % H
        bh = hw // H
        c = bh % C2
        b = bh // C2

        c_even = c // 2
        stride = H * W
        in_idx = b * (C2 * stride) + c_even * stride + h * W + w
        gate_idx = in_idx + stride

        if start < n1:
            a = tl.load(x1_ptr + in_idx, mask=mask, other=0.0)
            bgt = tl.load(x1_ptr + gate_idx, mask=mask, other=0.0)
        else:
            a = tl.load(x2_ptr + in_idx, mask=mask, other=0.0)
            bgt = tl.load(x2_ptr + gate_idx, mask=mask, other=0.0)

        sigmoid = 1.0 / (1.0 + tl.exp(-bgt.to(tl.float32)))
        res = (a * sigmoid).to(out_ptr.dtype.element_ty)

        tl.store(out_ptr + (offs - out_offset), res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        B, C2, H, W = x1.shape
        n1 = x1.numel()
        n2 = x2.numel()
        out = torch.empty((B, self.in_channels, H, W), dtype=x1.dtype, device=x1.device)
        if out.numel() == 0:
            return out
        BLOCK = 1024
        grid = (256,)
        _glu_cat_kernel[grid](
            x1,
            x2,
            out,
            n1,
            n2,
            n1,
            C2,
            H,
            W,
            BLOCK=BLOCK,
        )
        return out
