import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, weight_ptr, out_ptr,
    pad_width, pad_height, value,
    N, H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    # out shape: (N, C, OH, OW) where OH = H + 2*pad_height, OW = W + 2*pad_width
    # total output elements = N * C * OH * OW
    total = N * OH * OW
    # flatten over (N, C, OH, OW); C is folded into N*C
    nc = N * 3  # in_channels = 3
    # grid programs loop over tiles of BLOCK elements
    for start in range(0, total, tl.num_programs(0) * BLOCK):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        # decompose flat index into (nc, oh, ow)
        ow = offs % OW
        tmp = offs // OW
        oh = tmp % OH
        nci = tmp // OH
        # source coordinate in x (unpadded): subtract pad
        sh = oh - pad_height
        sw = ow - pad_width
        in_bounds = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W) & mask
        # load x at (nci, sh, sw) -> flat x index = nci * H * W + sh * W + sw
        x_flat = nci * H * W + sh * W + sw
        xv = tl.load(x_ptr + x_flat, mask=in_bounds, other=0.0)
        xv = tl.where(in_bounds, xv, value)
        # weight is full padded shape (N, C, OH, OW)
        wv = tl.load(weight_ptr + offs, mask=mask, other=0.0)
        # addcmul: x + weight * x  (x here is the padded x)
        result = xv + wv * xv
        tl.store(out_ptr + offs, result, mask=mask)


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
        total = self.N * self.C * self.OH * self.OW
        BLOCK = 1024
        grid = (256,)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            self.pad_width, self.pad_height, self.value,
            self.N, self.H, self.W, self.OH, self.OW,
            BLOCK=BLOCK,
        )
        return out
