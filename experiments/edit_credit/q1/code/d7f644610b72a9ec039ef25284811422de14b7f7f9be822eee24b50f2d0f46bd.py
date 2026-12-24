import torch
import triton
import triton.language as tl


# Row-wise product of ceil(x) over dim=1 (keepdim=True).
# One program per row.  Each program tiles the row in BLOCK_SIZE chunks and
# multiplies every element into an fp64 accumulator.  ceil() yields exact
# integer-valued floats (well below 2**53), so accumulating in fp64 and casting
# back to the source dtype reproduces torch.prod(ceil(x), dim=1) exactly.
@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, R, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    acc = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        v = tl.load(base + offs, mask=m, other=1.0)
        acc = acc * tl.ceil(v).to(tl.float64)
    p = tl.sum(acc, axis=0)
    tl.store(out_ptr + row, p.to(out_ptr.dtype.element_ty))


def _ceil_prod(x):
    R, N = x.shape
    out = torch.empty((R, 1), dtype=x.dtype, device=x.device)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _ceil_prod_kernel[(R,)](x, out, R, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.dim() == 2 and x.shape[1] > 0:
            return _ceil_prod(x)
        # degenerate shapes (1D / 0 cols): match torch.prod(dim=1, keepdim=True)
        return torch.prod(torch.ceil(x), dim=1, keepdim=True)
