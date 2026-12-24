import torch
import triton
import triton.language as tl


@triton.jit
def _add_nan_to_num_kernel(
    Xp, Yp, Op,
    scale,
    total,
    BLOCK_SIZE: tl.constexpr,
    FP32_MAX: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(Xp + offs, mask=mask)
    y = tl.load(Yp + offs, mask=mask)
    s = x + y
    sf = (s == s) & (s != FP32_MAX) & (s != -FP32_MAX)
    val = tl.where(sf, s, tl.where(s < 0.0, -FP32_MAX, 0.0))
    out = val * scale
    tl.store(Op + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _add_nan_to_num_kernel[grid](
            x, y, out,
            self.scale_factor,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
            FP32_MAX=3.4028234663852886e38,
        )
        return out
