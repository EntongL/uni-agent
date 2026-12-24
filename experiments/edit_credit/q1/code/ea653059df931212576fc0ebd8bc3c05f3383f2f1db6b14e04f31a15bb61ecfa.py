import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: x = torch.tanh(x); x = F.softmax(x, dim=1); return x
#   out[r, n] = exp(tanh(x[r, n]) - rowmax[r]) / sum_k exp(tanh(x[r, k]) - rowmax[r])
#
# Design for the BiSheng NPU (avoid UB overflow):
#   * Each program owns ONE row (BLOCK_R == 1) so every tile is a small 1-D
#     [1, BLOCK_N] vector -- no big 2-D local-memory tile is ever materialized.
#   * The grid is a fixed number of programs (NO); each program strides over its
#     assigned rows with tl.range.  NO and BLOCK_R are constexpr so the compiler
#     can statically bound the uniform-data (UB) allocation; only the small row
#     tile lives in local memory.
#   * The softmax is numerically stable via a running max/sum (max is finite
#     because tanh in [-1,1] is bounded) and the max-shifted exp is <= 1, so no
#     overflow and no weight underflows to 0.

BLOCK_N = 256  # inner (softmax) dim = channels * H * W = 3*256*256... = N


@triton.jit
def _tanh_softmax_kernel(X, OUT, R, N,
                         NO: tl.constexpr, BLOCK_R: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    RPT = (R + NO - 1) // NO
    for i in tl.range(0, RPT):
        r = pid + i * NO
        if r < R:
            n_off = tl.arange(0, BLOCK_N)
            mask = n_off < N
            base = r * N
            x = tl.load(X + base + n_off, mask=mask, other=0.0)
            t = tl.tanh(x)
            # softmax over the row with running (max, sum)
            tmax = tl.max(t, 0)
            e = tl.exp(t - tmax)
            e = tl.where(mask, e, 0.0)
            s = tl.sum(e, 0)
            o = e / s
            tl.store(OUT + base + n_off, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        R = x.shape[0] * x.shape[1]
        N = x.numel() // R
        x2 = x.view(R, N)
        out = torch.empty_like(x2)

        NO = 256  # fixed number of programs
        _tanh_softmax_kernel[(NO,)](x2, out, R, N,
                                    NO=NO, BLOCK_R=1, BLOCK_N=BLOCK_N)
        return out.view(shape)
