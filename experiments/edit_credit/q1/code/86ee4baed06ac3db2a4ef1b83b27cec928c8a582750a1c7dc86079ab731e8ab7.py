import torch
import triton
import triton.language as tl


# Row-wise product of ceil(x) over dim=1 (keepdim=True).
#
# One program per row.  Each element of the row is loaded (scalar, unmasked) and
# multiplied into a scalar accumulator via a plain scalar-broadcast multiply; the
# loop is fully unrolled at compile time.  ceil() yields integer-valued floats,
# so the row product is an exact integer held exactly in fp32 for realistic
# magnitudes.  Only tl.load / tl.ceil / tl.full / tl.program_id / tl.store are
# used -- none of the ops that failed on this backend (fp64 broadcast 'vbrc' or
# tl.sum).
@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    acc = tl.full((), 1.0, tl.float32)
    for i in tl.static_range(BLOCK_SIZE):
        e = tl.load(base + i)
        acc = acc * tl.ceil(e)
    tl.store(out_ptr + row, acc)


def _ceil_prod(x):
    R, N = x.shape
    out = torch.empty((R, 1), dtype=x.dtype, device=x.device)
    _ceil_prod_kernel[(R,)](x, out, N, BLOCK_SIZE=N)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.dim() == 2 and x.shape[1] > 0:
            return _ceil_prod(x)
        # degenerate shapes (1D / 0 cols): match torch.prod(dim=1, keepdim=True)
        return torch.prod(torch.ceil(x), dim=1, keepdim=True)
