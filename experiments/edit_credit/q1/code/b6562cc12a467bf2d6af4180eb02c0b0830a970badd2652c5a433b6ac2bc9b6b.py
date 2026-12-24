import torch
import triton
import triton.language as tl


@triton.jit
def _tc_kernel(x_ptr, out_ptr,
               R, C,
               BM: tl.constexpr, BN: tl.constexpr):
    # x: [R, C] row-major contiguous (R=dim1 size, C=dim2 size).
    # ref: out = cumsum(transpose(x), dim=1)  -> out[j, j'] = sum_{k=0..j'} x[k, j]
    #   (transpose swaps the two dims; the cumsum over dim2 of the transpose equals a
    #    column-prefix over rows k of x, capped at j'.)
    #
    # Per row-block program (j in [p0, p0+BM)), all cols j':
    #   out[j, j'] = sum_{k=0..j'} x[k, j]
    # One masked load-and-reduce per (j, j'): mask k <= j' selects exactly the
    # prefix of rows. All masks are 2D broadcast (no 1D-block reshape).
    p0 = tl.program_id(0) * BM
    j = p0 + tl.arange(0, BM)
    mj = j < R

    for j0 in range(0, C, BN):
        jprime = j0 + tl.arange(0, BN)
        mjprime = jprime < C

        k = tl.arange(0, BN)
        mask = (k[:, None] <= jprime[None, :]) & (k[:, None] < R) & mj[None, :]
        vals = tl.load(x_ptr + k[:, None] * C + j[None, :], mask=mask, other=0.0)
        res = tl.sum(vals, axis=0)

        tl.store(out_ptr + j[:, None] * C + jprime[None, :], res,
                 mask=mj[:, None] & mjprime[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)
        BM = 16
        BN = 16
        grid = (triton.cdiv(R, BM),)
        _tc_kernel[grid](x, out, R, C, BM=BM, BN=BN)
        return out
