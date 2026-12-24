import torch
import triton
import triton.language as tl


@triton.jit
def _add_nanto_scale_kernel(X, Y, Out,
                            numel,
                            scale,
                            pos_fmax, neg_fmin,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    s = x + y
    # NaN detection: only a NaN compares unequal to itself.
    is_nan = s != s
    # |s| > fmax means s is infinite (no finite float exceeds the max).
    is_inf = tl.abs(s) > pos_fmax
    is_pos_inf = is_inf & (s > 0)
    is_neg_inf = is_inf & (s < 0)
    val = tl.where(is_nan, 0.0, s)
    val = tl.where(is_pos_inf, pos_fmax, val)
    val = tl.where(is_neg_inf, neg_fmin, val)
    val = val * scale
    tl.store(Out + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        pos_fmax = torch.finfo(x.dtype).max
        neg_fmin = torch.finfo(x.dtype).min
        _add_nanto_scale_kernel[grid](
            x, y, out, numel,
            self.scale_factor,
            pos_fmax, neg_fmin,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
