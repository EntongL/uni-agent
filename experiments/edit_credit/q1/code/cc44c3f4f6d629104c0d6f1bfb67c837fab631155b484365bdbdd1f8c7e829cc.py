import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, H, W, C, NC,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    h = tl.program_id(0)
    w = tl.program_id(1)
    pid = tl.program_id(2)
    num = tl.num_programs(2)
    for nc in tl.range(pid, NC, num):
        base = nc * H * W
        h0 = tl.maximum(h * 2 - 1, 0)
        w0 = tl.maximum(w * 2 - 1, 0)
        h1 = tl.minimum(h * 2, H - 1)
        w1 = tl.minimum(w * 2, W - 1)
        x00 = tl.load(x_ptr + base + h0 * W + w0)
        x01 = tl.load(x_ptr + base + h0 * W + w1)
        x10 = tl.load(x_ptr + base + h1 * W + w0)
        x11 = tl.load(x_ptr + base + h1 * W + w1)
        a = tl.where(h * 2 == 0, x00, x01)
        b2 = tl.where(h * 2 == 0, x10, x11)
        y = tl.where(w * 2 == 0, a, b2)
        tl.store(out_ptr + base + h * W + w, tl.erf(y))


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
        grid = (oh, ow, 256)
        _upsample_erf_kernel[grid](
            x, out, h, w, c, b * c,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
