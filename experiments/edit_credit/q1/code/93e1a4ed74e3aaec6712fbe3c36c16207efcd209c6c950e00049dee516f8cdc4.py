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
    dtype = x.dtype
    s = x + y

    # dtype-aware max finite magnitude
    if dtype == tl.float32:
        maxmag = tl.full((), 3.4028234663852886e38, dtype=dtype)
    else:
        maxmag = tl.full((), 1.7976931348623157e308, dtype=dtype)

    # NaN detection: NaN != NaN
    is_nan = s != s
    # infinities have |s| == +inf which compares > any finite magnitude
    posinf = (s > maxmag)
    neginf = (s < -maxmag)

    zero = tl.zeros((), dtype=dtype)
    negmax = -maxmag
    s = tl.where(is_nan, zero, s)
    s = tl.where(posinf, maxmag, s)
    s = tl.where(neginf, negmax, s)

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
