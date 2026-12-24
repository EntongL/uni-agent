import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ge_kernel(
    x_ptr, out_ptr,
    N, H, W,
    pad_top, pad_bottom, pad_left, pad_right,
    constant,
    BLOCK: tl.constexpr,
):
    # Output shape: (N, 1, H + pad_top + pad_bottom, W + pad_left + pad_right)
    out_h = H + pad_top + pad_bottom
    out_w = W + pad_left + pad_right
    total = N * out_h * out_w

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # linear index in output
    ow = offs % out_w
    oh = (offs // out_w) % out_h
    n = offs // (out_w * out_h)

    # map to input coords
    ih = oh - pad_top
    iw = ow - pad_left

    in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    in_idx = (n * H + ih) * W + iw
    val = tl.load(x_ptr + in_idx, mask=in_mask & mask, other=constant)
    result = (val >= 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_value, constant):
        super().__init__()
        self.pad_top, self.pad_bottom, self.pad_left, self.pad_right = pad_value
        self.constant = constant

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = H + self.pad_top + self.pad_bottom
        out_w = W + self.pad_left + self.pad_right
        out = torch.empty((N, C, out_h, out_w), dtype=torch.bool, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _pad_ge_kernel[grid](
            x, out,
            N, H, W,
            self.pad_top, self.pad_bottom, self.pad_left, self.pad_right,
            self.constant,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
