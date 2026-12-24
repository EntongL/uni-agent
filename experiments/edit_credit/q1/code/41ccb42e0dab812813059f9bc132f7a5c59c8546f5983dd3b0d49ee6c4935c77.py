import torch
import triton
import triton.language as tl


@triton.jit
def _add_nanto_scale_kernel(X, Y, Out,
                            numel,
                            scale,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    s = x + y
    # float32 sentinels (fp32 finite range is ~1.03e38, far below fp64 max).
    pos_fmax = 3.4028234663852886e38
    neg_fmin = -3.4028234663852886e38
    # NaN detection: only a NaN compares unequal to itself.
    is_nan = s != s
    # |s| > fmax means s is infinite (no finite float32 exceeds the max).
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
        _add_nanto_scale_kernel[grid](
            x, y, out, numel,
            self.scale_factor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
