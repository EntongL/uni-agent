import torch
import torch.nn as nn
import triton
import triton.language as tl


# Generic rank<=4 row-major flip+abs elementwise kernel.
# OUT[o_lin] = abs(X[permuted_lin(o)]) where for each flipped dim d,
# coord d maps i -> S_d - 1 - i (inverse permutation equals itself for flip).
@triton.jit
def _flip_abs_generic(X, OUT, TOTAL,
                      flip0, flip1, flip2, flip3,
                      S0, S1, S2, S3,
                      BLK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLK
    offs = base + tl.arange(0, BLK)
    mask = offs < TOTAL

    s3 = S3
    s2 = S2
    s1 = S1
    s0 = S0
    st2 = s3
    st1 = s2 * s3
    st0 = s1 * s2 * s3

    t03 = offs
    d0 = t03 // st0
    r0 = t03 - d0 * st0
    d1 = r0 // st1
    r1 = r0 - d1 * st1
    d2 = r1 // st2
    d3 = r1 - d2 * st2  # st3 == 1

    sd0 = d0
    sd1 = d1
    sd2 = d2
    sd3 = d3
    if flip0:
        sd0 = (s0 - 1) - d0
    if flip1:
        sd1 = (s1 - 1) - d1
    if flip2:
        sd2 = (s2 - 1) - d2
    if flip3:
        sd3 = (s3 - 1) - d3

    src_lin = sd0 * st0 + sd1 * st1 + sd2 * st2 + sd3
    val = tl.abs(tl.load(X + src_lin, mask=mask))
    tl.store(OUT + offs, val, mask=mask)


def _d(shape, i, default=1):
    return shape[i] if i < len(shape) else default


def _fb(flip_dims, i):
    return bool(i in flip_dims)


class ModelNew(nn.Module):
    def __init__(self, flip_dims):
        super().__init__()
        self.flip_dims = tuple(int(d) for d in flip_dims)

    def forward(self, x):
        x2 = x.contiguous()
        shape = x2.shape
        out = torch.empty_like(x2)
        total = x2.numel()
        if total == 0:
            return out

        S0 = _d(shape, 0)
        S1 = _d(shape, 1)
        S2 = _d(shape, 2)
        S3 = _d(shape, 3)

        BLK = 256
        grid = (triton.cdiv(total, BLK),)
        _flip_abs_generic[grid](
            x2, out, total,
            _fb(self.flip_dims, 0), _fb(self.flip_dims, 1),
            _fb(self.flip_dims, 2), _fb(self.flip_dims, 3),
            S0, S1, S2, S3,
            BLK=BLK,
        )
        return out
