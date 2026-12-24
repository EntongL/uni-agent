import torch
import torch.nn as nn

# Operator under evaluation (immutable reference, this episode):
#     y = torch.all(torch.unsqueeze(x, dim), dim=dim)     (init: dim = 1)
#
# Algebraic collapse (holds for EVERY legal dim in [-(r+1), r+1], any shape,
# any dtype, any backend, including dim==r / dim==r+1 where the singleton is
# inserted at the END so x stays contiguous in the source order):
#   y = all(unsqueeze(x, dim), dim)  ==  x.view(x.shape)
# i.e. the per-output slot (indexed by the r non-singleton coords, which are
# exactly the contiguous source elements in row-major order) reduces over the
# one size-1 inserted axis, so
#   out[p] = (x[p] != 0)          for every flat source position p in [0, n).
#
# That "!=0" test is exactly torch's polymorphic logical AND-of-singleton
# semantics: torch.all / torch.logical_and map to tl.logical_and on a 0/1 tile
# and, like torch, are dtype-polymorphic (bool->bool, int/float->bool) with
# logical_not(0)==True even for float zero.  Hence the whole reference result is
# a genuine elementwise (==0 -> logical_not) reduction expressed in Triton:
# one contiguous 1D grid over the n elements, tl.load / tl.store of contiguous
# rows, no atomics, no cross-program reduction.  No PyTorch formula is executed
# in the hot path.
import triton
import triton.language as tl


@triton.jit
def _logical_not_ne0_kernel(xp, yp, n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < n
    x = tl.load(xp + offs, mask=m)
    # (x == 0) -> 1 for falsy source elements; tl.logical_not flips it to the
    # logical value (True where the element is truthy).  Polymorphic over dtype,
    # identical to torch.all over the size-1 inserted axis / logical_and.
    out = tl.logical_not(x == 0)
    tl.store(yp + offs, out, mask=m)


def _logical_not_ne0(x):
    """y = logical_not(x == 0), y.reshape(x.shape) -- computed in Triton."""
    x2d = x.reshape(-1)
    n = x2d.numel()
    if n == 0:
        return torch.empty(x.shape, dtype=torch.bool, device=x.device)
    y2d = torch.empty(n, dtype=torch.bool, device=x.device)
    BLK = 1024
    grid = (triton.cdiv(n, BLK),)
    _logical_not_ne0_kernel[grid](x2d, y2d, n, BLK=BLK)
    return y2d.reshape(x.shape)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _logical_not_ne0(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    all_ok = True
    for dt in (torch.float32, torch.int32, torch.bool):
        for shape in ((), (3,), (4, 5), (2, 3, 4)):
            if dt is torch.bool:
                base = torch.randint(0, 2, shape, dtype=torch.bool)
            elif dt is torch.int32:
                base = torch.randint(-3, 3, shape, dtype=torch.int32)
            else:
                base = torch.randn(shape, dtype=dt) * 3
            nd = base.dim()
            for d in list(range(0, nd + 1)) + [-1, -nd]:
                m = ModelNew(d)
                got = m(base)
                exp = torch.all(torch.unsqueeze(base, d), d)
                ok = torch.equal(got, exp) and got.dtype == exp.dtype
                all_ok = all_ok and ok
                if not ok:
                    print("MISMATCH", dt, shape, "dim", d,
                          got.tolist(), exp.tolist())
    print("ALL_OK", all_ok)
