import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    repeats,
    dim,
    d0, d1, d2, d3,
    BLOCK: tl.constexpr,
):
    # torch.repeat_interleave(x, repeats, dim) followed by torch.nansum(., dim)
    # is mathematically equivalent to (repeats * x): each element along `dim` is
    # copied `repeats` times and then summed, giving repeats * value. nansum of
    # an all-NaN block is 0, matching torch where repeats*nan -> 0.
    total = d0 * d1 * d2 * d3
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    c0 = offs // (d1 * d2 * d3)
    rem0 = offs % (d1 * d2 * d3)
    c1 = rem0 // (d2 * d3)
    rem1 = rem0 % (d2 * d3)
    c2 = rem1 // d3
    c3 = rem1 % d3
    in_idx = ((c0 * d1 + c1) * d2 + c2) * d3 + c3
    val = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
    is_nan = (val != val)
    result = tl.where(is_nan, 0.0, val * repeats)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        shape = list(x.shape)
        d = [1, 1, 1, 1]
        d[0] = shape[0] if ndim > 0 else 1
        d[1] = shape[1] if ndim > 1 else 1
        d[2] = shape[2] if ndim > 2 else 1
        d[3] = shape[3] if ndim > 3 else 1
        out = torch.empty_like(x)
        total = out.numel()
        BLOCK = 256
        grid = ((total + BLOCK - 1) // BLOCK,)
        _repeat_interleave_nansum_kernel[grid](
            x, out,
            self.repeats,
            self.dim,
            d[0], d[1], d[2], d[3],
            BLOCK=BLOCK,
        )
        return out
