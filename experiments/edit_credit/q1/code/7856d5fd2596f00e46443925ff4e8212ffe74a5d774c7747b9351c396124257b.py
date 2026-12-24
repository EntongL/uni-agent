import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, H, W, N, C,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    h = tl.program_id(0)
    w = tl.program_id(1)
    nc = tl.program_id(2)
    b = nc // C
    c = nc % C
    base = (b * C + c) * H * W
    h0 = (h * 2) - 1
    w0 = (w * 2) - 1
    for dh in tl.range(0, 2):
        for dw in tl.range(0, 2):
            i = h0 + dh
            j = w0 + dw
            if i >= 0 and i < H and j >= 0 and j < W:
                val = tl.load(x_ptr + base + i * W + j)
                out_val = tl.erf(val)
                tl.store(out_ptr + base + h * W + w, out_val)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        oh = h * 2
        ow = w * 2
        out = torch.empty((b, c, oh, ow), dtype=x.dtype, device=x.device)
        grid = (oh, ow, b * c)
        _upsample_erf_kernel[grid](
            x, out, h, w, b, c,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
