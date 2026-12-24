import torch
import triton
import triton.language as tl


@triton.jit
def _add_nan_to_num_scale_kernel(
    X, Y, Out,
    scale_factor,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    s = x + y
    # torch.nan_to_num default: nan->0, posinf->max, neginf->-max
    pos_max = tl.maximum(tl.full((), 0.0, dtype=tl.float32), 0.0)
    # use dtype-aware extremes
    dtype = x.dtype
    if dtype == tl.float32:
        pos_max = 3.4028234663852886e38
        neg_min = -3.4028234663852886e38
    else:
        pos_max = 1.7976931348623157e308
        neg_min = -1.7976931348623157e308
    pos_max = pos_max.to(dtype)
    neg_min = neg_min.to(dtype)
    s = tl.where(tl.isnan(s), tl.zeros((), dtype=dtype), s)
    s = tl.where(tl.isposinf(s), pos_max, s)
    s = tl.where(tl.isneginf(s), neg_min, s)
    r = s * scale_factor.to(dtype)
    tl.store(Out + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_nan_to_num_scale_kernel[grid](
            x, y, out,
            self.scale_factor,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
