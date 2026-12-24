import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, weight_ptr, out_ptr,
    pad_width, pad_height, value,
    C, H, W, OH, OW, total,
    BLOCK: tl.constexpr,
):
    for start in range(0, total, tl.num_programs(0) * BLOCK):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        ow = offs % OW
        tmp = offs // OW
        oh = tmp % OH
        nci = tmp // OH  # in [0, N*C)
        sh = oh - pad_height
        sw = ow - pad_width
        in_bounds = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W) & mask
        x_flat = nci * H * W + sh * W + sw
        xv = tl.load(x_ptr + x_flat, mask=in_bounds, other=0.0)
        wv = tl.load(weight_ptr + offs, mask=mask, other=0.0)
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
            self.C, self.H, self.W, self.OH, self.OW, total,
            BLOCK=BLOCK,
        )
        return out
