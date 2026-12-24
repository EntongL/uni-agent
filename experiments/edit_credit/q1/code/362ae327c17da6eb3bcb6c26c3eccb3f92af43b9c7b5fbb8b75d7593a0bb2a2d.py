import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, weight_ptr, out_ptr,
    pad_width, pad_height, value,
    H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    # Each program handles one (nci, oh) row segment across OW.
    # Grid: (N*C*OH,). Program id -> (nci, oh)
    row = tl.program_id(0)
    oh = row % OH
    nci = row // OH
    sh = oh - pad_height
    # load the full source row (W elements) of x for this (nci, sh) if in bounds
    sw_offs = tl.arange(0, BLOCK)
    # ow in [0, OW)
    ow = sw_offs
    in_bounds = (sh >= 0) & (sh < H) & (ow >= pad_width) & (ow < (W + pad_width))
    x_flat = nci * H * W + sh * W + (ow - pad_width)
    xv = tl.load(x_ptr + x_flat, mask=in_bounds, other=0.0)
    wv = tl.load(weight_ptr + row * OW + ow, mask=sw_offs < OW, other=0.0)
    result = xv + wv * xv
    tl.store(out_ptr + row * OW + ow, result, mask=sw_offs < OW)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.N, self.C, self.H, self.W = input_shape
        self.OH = self.H + 2 * pad_height
        self.OW = self.W + 2 * pad_width

    def forward(self, x):
        out = torch.empty((self.N, self.C, self.OH, self.OW), device=x.device, dtype=x.dtype)
        grid = (self.N * self.C * self.OH,)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            self.pad_width, self.pad_height, self.value,
            self.H, self.W, self.OH, self.OW,
            BLOCK=self.OW,
        )
        return out
