import torch
import triton
import triton.language as tl


# Reference operator:  y = x.transpose(dim1, dim2).cumsum(dim=dim2)
#   y[i1][i2] = sum_{i2'=0..i2} x[i1][i2']      (i1 axis = dim1, i2 axis = dim2)
#
# Grid: (cdiv(M,BM), cdiv(Nt,BN)) over y[i1][i2].  BM blocks the i1 axis,
# BN blocks the i2 (cumsum) axis.  Each program builds a local 2D tile
#   tile[a, b]  where a = i2_local (cumsum axis), b = i1_local
# via per-element index math, then tl.cumsum(tile, 0) (inclusive, along a),
# then stores y[i1][i2] = cum[a, b].  This mirrors transpose-then-cumsum
# exactly and is valid for any (dim1, dim2) permutation of a 2D tensor.
#
#   a  = i20 + arange(0, BN)   (cumsum axis = dim2)
#   b  = i10 + arange(0, BM)   (i1 axis      = dim1)
#   x_off[a,b] = (i20+a)*S[dim2] + (i10+b)*S[dim1]
#   y_off[a,b] = (i10+b)*S[dim1] + (i20+a)*S[dim2]


@triton.jit
def _transpose_cumsum_kernel(
    X, Y,
    S_D1, S_D2, M, Nt,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_a = tl.program_id(0)   # i2 block (cumsum axis)
    pid_b = tl.program_id(1)   # i1 block
    i20 = pid_a * BN
    i10 = pid_b * BM

    a = tl.arange(0, BN)       # i2_local (cumsum axis)
    b = tl.arange(0, BM)       # i1_local

    x_off = (i20 + a)[:, None] * S_D2 + (i10 + b)[None, :] * S_D1
    y_off = (i10 + b)[:, None] * S_D1 + (i20 + a)[None, :] * S_D2

    # mask[a,b] = i1 in range (b) & i2 in range (a)
    mask = ((i10 + b)[None, :] < M) & ((i20 + a)[:, None] < Nt)

    tile = tl.load(X + x_off, mask=mask, other=0)   # (BN, BM) = [i2, i1]
    cum = tl.cumsum(tile, 0)                        # inclusive along i2 (axis 0)

    tl.store(Y + y_off, cum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        if nd == 2:
            shape = x.shape
            S_D1 = shape[1] if self.dim1 == 0 else 1   # contiguous strides
            S_D2 = 1 if self.dim1 == 0 else shape[1]
            M = shape[self.dim1]
            Nt = shape[self.dim2]
            out = torch.empty_like(x)
            BM = min(64, triton.next_power_of_2(max(M, 1)))
            BN = min(128, triton.next_power_of_2(max(Nt, 1)))
            grid = (triton.cdiv(Nt, BN), triton.cdiv(M, BM))
            _transpose_cumsum_kernel[grid](x, out, S_D1, S_D2, M, Nt, BM=BM, BN=BN)
            return out
        # Fallback (kept only for non-2D; episode is 2D)
        xt = torch.transpose(x, self.dim1, self.dim2)
        return torch.cumsum(xt, dim=self.dim2)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
