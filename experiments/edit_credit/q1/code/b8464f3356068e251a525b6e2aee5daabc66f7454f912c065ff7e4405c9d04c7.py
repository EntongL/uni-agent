import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    repeats,
    dim,
    # input dims (padded to 4)
    d0, d1, d2, d3,
    # output dims: input dims (nansum reduces the repeated dim back to input size)
    o_d0, o_d1, o_d2, o_d3,
):
    # torch.repeat_interleave(x, repeats, dim) then torch.nansum(., dim)
    # The repeated axis has length d[dim]*repeats; nansum over it collapses it
    # back to d[dim]. For each output coordinate (== input coordinate), the
    # repeated block consists of `repeats` identical copies of x[coord], so the
    # nansum = repeats * x[coord] (or 0 if x[coord] is NaN, since nansum of an
    # all-NaN block yields 0).
    o_idx = tl.program_id(0)

    # Decompose output linear index into coords c0..c3
    c0 = o_idx // (o_d1 * o_d2 * o_d3)
    rem0 = o_idx % (o_d1 * o_d2 * o_d3)
    c1 = rem0 // (o_d2 * o_d3)
    rem1 = rem0 % (o_d2 * o_d3)
    c2 = rem1 // o_d3
    c3 = rem1 % o_d3

    # Input coordinate equals output coordinate (same shape after reduction).
    in_idx = ((c0 * d1 + c1) * d2 + c2) * d3 + c3
    val = tl.load(x_ptr + in_idx)
    is_nan = (val != val)
    result = tl.where(is_nan, 0.0, val * repeats)
    tl.store(out_ptr + o_idx, result)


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
        for i in range(ndim):
            d[i] = shape[i]
        # Output shape equals input shape (the repeated dim is reduced by nansum).
        out = torch.empty_like(x)
        total = out.numel()
        grid = (total,)
        _repeat_interleave_nansum_kernel[grid](
            x, out,
            self.repeats,
            self.dim,
            d[0], d[1], d[2], d[3],
            d[0], d[1], d[2], d[3],
        )
        return out
