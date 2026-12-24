import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, H, W, SCALE, OUT_H, OUT_W,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    N = H * W
    for i in tl.range(pid, N, tl.num_programs(0)):
        h = i // W
        w = i % W
        v = tl.load(x_ptr + i)
        f = SCALE * tl.erf(v)
        oh0 = h * SCALE
        ow0 = w * SCALE
        tl.store(out_ptr + oh0 * OUT_W + ow0, f)
        tl.store(out_ptr + oh0 * OUT_W + ow0 + 1, f)
        tl.store(out_ptr + (oh0 + 1) * OUT_W + ow0, f)
        tl.store(out_ptr + (oh0 + 1) * OUT_W + ow0 + 1, f)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C, H * self.scale_factor, W * self.scale_factor),
                          device=x.device, dtype=x.dtype)
        grid = (256, 1, 1)
        _upsample_erf_kernel[grid](
            x, out, H, W, self.scale_factor,
            H * self.scale_factor, W * self.scale_factor, BLOCK=1)
        return out
