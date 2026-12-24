import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, H, W, SCALE, OUT_H, OUT_W,
                         BLOCK: tl.constexpr):
    N = H * W
    for i in tl.range(tl.program_id(0), N, tl.num_programs(0)):
        bc = i // N
        rem = i % N
        h = rem // W
        w = rem % W
        v = tl.load(x_ptr + bc * H * W + rem)
        f = tl.erf(v)
        oh0 = h * SCALE
        ow0 = w * SCALE
        base = bc * OUT_H * OUT_W
        tl.store(out_ptr + base + oh0 * OUT_W + ow0, f)
        tl.store(out_ptr + base + oh0 * OUT_W + ow0 + 1, f)
        tl.store(out_ptr + base + (oh0 + 1) * OUT_W + ow0, f)
        tl.store(out_ptr + base + (oh0 + 1) * OUT_W + ow0 + 1, f)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self._scale_int = int(scale_factor)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        s = self._scale_int
        out = torch.empty((B, C, H * s, W * s),
                          device=x.device, dtype=x.dtype)
        grid = (256, 1, 1)
        _upsample_erf_kernel[grid](
            x, out, H, W, s, H * s, W * s, BLOCK=1)
        return out
