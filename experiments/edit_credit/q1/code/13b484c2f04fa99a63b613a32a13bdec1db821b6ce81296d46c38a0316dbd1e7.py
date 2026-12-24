import torch
import triton
import triton.language as tl


@triton.jit
def _trans_cumsum_kernel(
    X, O,
    M, N,
    dim1, dim2,
    B: tl.constexpr,
):
    # x: contiguous 2-D, shape (M, N) with x.stride() == (N, 1).
    # op = torch.cumsum(torch.transpose(x, dim1, dim2), dim=dim2)   -> shape (N, M)
    #
    # Fused identity (both (dim1, dim2) orders):
    #   out[i, j] = sum_{k <= j} x[k, i]
    # so out's column-major (i-major) layout == x's row-major (k-major) layout.
    #
    # Each program handles one fixed i and one contiguous block of the
    # cumulative axis j (width B).  Reading x[k, i] for k in [start, start+B)
    # is contiguous in memory (stride-1), and out[i, start:B] is contiguous in
    # memory (stride-N).  A 1-D inclusive cumsum over that block is EXACT.
    i = tl.program_id(0)          # row of out / column of x, in [0, M)
    blk = tl.program_id(1)        # block of the cumulative axis j, in [0, cdiv(N,B))

    start = blk * B
    offs = start + tl.arange(0, B)
    m = offs < N                  # in-bounds mask on the cumulative axis j
    xrow = i * N                  # base of x column i (x[k, i] = X[i*N + k])

    vals = tl.load(X + xrow + offs, mask=m, other=0.0)   # [B] contiguous
    acc = tl.cumsum(vals, axis=0)                        # [B] inclusive prefix
    obase = i * N + start                                # out[i, start:B]
    tl.store(O + obase + tl.arange(0, B) * N, acc, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        O = torch.empty((N, M), device=x.device, dtype=x.dtype)
        B = 32
        grid = (M, triton.cdiv(N, B))
        _trans_cumsum_kernel[grid](
            x, O, M, N, self.dim1, self.dim2,
            B=B,
        )
        return O
