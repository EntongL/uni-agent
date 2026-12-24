import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    repeats,
    dim,
    # input dims
    x_ndim,
    d0, d1, d2, d3,
    # output dims (== input dims, repeat_interleave does not change shape)
    o_d0, o_d1, o_d2, o_d3,
    BLOCK: tl.constexpr,
):
    # Each program handles one output element index along dim.
    # We compute the linear output index from the program id.
    # Output shape equals input shape.
    # We map pid -> output linear index, then decompose into coords.
    # Sum over repeats copies of the source element along dim.
    # Since all copies are identical, result = repeats * x[src] (ignoring NaNs).

    # Total number of output elements
    total = o_d0 * o_d1 * o_d2 * o_d3
    # Number of elements along the reduction dim
    red = tl.where(dim == 0, o_d0,
         tl.where(dim == 1, o_d1,
         tl.where(dim == 2, o_d2, o_d3)))

    # elements before dim (outer) and after dim (inner)
    if dim == 0:
        outer = 1
        inner = o_d1 * o_d2 * o_d3
    elif dim == 1:
        outer = o_d0
        inner = o_d2 * o_d3
    elif dim == 2:
        outer = o_d0 * o_d1
        inner = o_d3
    else:
        outer = o_d0 * o_d1 * o_d2
        inner = 1

    # For each output position along dim, the source element is the same
    # (repeat_interleave with no repeats tensor copies the single element).
    # So out[o_idx] = repeats * x[src_idx] where src_idx is the input index
    # corresponding to the same outer/inner and dim coordinate (0-based source).
    # Since input and output share the same shape and same dim coordinate maps
    # to itself for the "first" copy, and all repeats are identical, the sum
    # over repeats of the identical value = repeats * value.

    pid = tl.program_id(0)
    o_idx = pid  # linear output index

    # Decompose output linear index into coords
    c0 = o_idx // (o_d1 * o_d2 * o_d3)
    rem0 = o_idx % (o_d1 * o_d2 * o_d3)
    c1 = rem0 // (o_d2 * o_d3)
    rem1 = rem0 % (o_d2 * o_d3)
    c2 = rem1 // o_d3
    c3 = rem1 % o_d3

    # Input coords: same, but along dim the source index is the same coordinate
    # (each output dim-coord maps to input dim-coord since shape unchanged and
    # each source element is repeated 'repeats' times to fill the dim axis).
    # Actually input shape == output shape, so input coord along dim == output coord.
    # The value at input[coords] is the source; out = repeats * that value.
    if dim == 0:
        s0 = c0
        s1 = c1
        s2 = c2
        s3 = c3
    elif dim == 1:
        s0 = c0
        s1 = c1
        s2 = c2
        s3 = c3
    elif dim == 2:
        s0 = c0
        s1 = c1
        s2 = c2
        s3 = c3
    else:
        s0 = c0
        s1 = c1
        s2 = c2
        s3 = c3

    # Linear input index
    in_idx = ((s0 * d1 + s1) * d2 + s2) * d3 + s3

    val = tl.load(x_ptr + in_idx)
    # nansum ignores NaNs; but if the value is NaN, repeat_interleave produces
    # repeats NaNs, nansum of all-NaN gives 0. Handle: if val is nan, result 0.
    is_nan = tl.math.isnan(val)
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
        # pad shape to 4
        d = [1, 1, 1, 1]
        for i in range(ndim):
            d[i] = shape[i]
        out = torch.empty_like(x)
        total = out.numel()
        grid = (total,)
        _repeat_interleave_nansum_kernel[grid](
            x, out,
            self.repeats,
            self.dim,
            ndim,
            d[0], d[1], d[2], d[3],
            d[0], d[1], d[2], d[3],
            BLOCK=1,
        )
        return out
