import torch
import triton
import triton.language as tl


# torch.nan_to_num defaults (float32):
#   nan -> 0.0
#   +inf -> +3.4028234663852886e+38
#   -inf -> -3.4028234663852886e+38
_POS_INF = 3.4028234663852886e38
_NEG_INF = -3.4028234663852886e38


@triton.jit
def _add_nan_to_num_scale_kernel(
    Xp, Yp, Op,
    N,
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    y = tl.load(Yp + offs, mask=mask)
    s = x + y
    s = tl.where(tl.isinf(s) & (s > 0), _POS_INF, s)
    s = tl.where(tl.isinf(s) & (s < 0), _NEG_INF, s)
    s = tl.where(tl.isnan(s), 0.0, s)
    s = s * scale
    tl.store(Op + offs, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_nan_to_num_scale_kernel[grid](
            x, y, out, N, self.scale_factor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
