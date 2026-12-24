import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_SIZE)
    row = X + r * N
    # Per-column rank (stable, ascending): rank[j] =
    #   #{c : x_c > x_j} + #{c : x_c == x_j and c < j}
    #   = #{c : x_c < x_j} + #{c : x_c == x_j and c > j}
    # Accumulate by looping over columns c (scalar) and vector ops over j.
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for c in range(0, N):
        xc = tl.load(row + c)
        xj = tl.load(row + offs_c)
        lt = (xj < xc).to(tl.int32)
        gt = (xj > xc).to(tl.int32)
        eq = (xj == xc).to(tl.int32)
        # tie-break: equal values with j > c count (stable -> earlier col first)
        tie = eq * (offs_c > c).to(tl.int32)
        rank += lt + gt + tie
    out = tl.sin(rank.to(tl.float32))
    tl.store(Y + r * N + offs_c, out)


def _next_pow2(n):
    b = 1
    while b < n:
        b *= 2
    return b


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        N = shape[1]
        x2 = x.view(M, N)
        out = torch.empty_like(x2)
        grid = (M,)
        _argsort_sin_kernel[grid](x2, out, N, BLOCK_SIZE=_next_pow2(N))
        return out.view(shape)
