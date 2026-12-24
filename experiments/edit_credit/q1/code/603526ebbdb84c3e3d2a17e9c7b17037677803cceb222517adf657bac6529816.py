import torch
import triton
import triton.language as tl


# Row-wise product of ceil(x) over dim=1 (keepdim=True).
#
# One program per row.  The row is loaded as a single full-size block (no mask,
# so no broadcast/'other' path is generated) and each element is multiplied into
# a scalar accumulator via a plain scalar-broadcast multiply.  ceil() yields
# integer-valued floats, so the row product is an exact integer held exactly in
# fp32 for realistic magnitudes.  A small 1D sum recovers the scalar result.
@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    v = tl.load(x_ptr + row * N + offs)
    c = tl.ceil(v)
    acc = tl.full((), 1.0, tl.float32)
    for i in range(BLOCK_SIZE):
        e = tl.load(x_ptr + row * N + i)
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
