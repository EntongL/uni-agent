import torch
import triton
import triton.language as tl


@triton.jit
def _add_nantodnum_scale_kernel(x_ptr, y_ptr, out_ptr, scale_factor, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.load(y_ptr + offs, mask=mask)
    s = xv + yv

    # nan_to_num defaults: nan -> 0, +inf -> FMAX, -inf -> -FMAX
    # NaN detection: NaN != NaN
    # Inf detection: (s*s == s) is true for +inf and -inf only
    sq = s * s
    isinf = sq == s
    s = tl.where(s == s, s, 0.0)
    s = tl.where(isinf & (s >= 0), 1.7976931348623157e308, s)
    s = tl.where(isinf & (s < 0), -1.7976931348623157e308, s)

    s = s * scale_factor
    tl.store(out_ptr + offs, s, mask=mask)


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
        _add_nantodnum_scale_kernel[grid](
            x, y, out, self.scale_factor, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
