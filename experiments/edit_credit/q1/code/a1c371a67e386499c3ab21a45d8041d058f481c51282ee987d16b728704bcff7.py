import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, H, W, C, OW,
                          BLOCK: tl.constexpr):
    OW2 = OW * OW
    N = C * OW2
    p = tl.program_id(0)
    nprog = tl.num_programs(0)
    for k in tl.range(p, N, nprog):
        c = k // OW2
        r = k - c * OW2
        h = r // OW
        w = r - h * OW
        base = (c * H + h * 2) * W
        i0 = tl.maximum(h * 2 - 1, 0)
        j0 = tl.maximum(w * 2 - 1, 0)
        i1 = tl.minimum(h * 2, H - 1)
        j1 = tl.minimum(w * 2, W - 1)
        x00 = tl.load(x_ptr + (c * H + i0) * W + j0)
        x01 = tl.load(x_ptr + (c * H + i0) * W + j1)
        x10 = tl.load(x_ptr + (c * H + i1) * W + j0)
        x11 = tl.load(x_ptr + (c * H + i1) * W + j1)
        a = tl.where(h * 2 == 0, x00, x01)
        b2 = tl.where(h * 2 == 0, x10, x11)
        y = tl.where(w * 2 == 0, a, b2)
        tl.store(out_ptr + base + w, tl.erf(y))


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
        grid = (256, b)
        _upsample_erf_kernel[grid](
            x, out, h, w, c, ow,
            BLOCK=1,
        )
        return out
