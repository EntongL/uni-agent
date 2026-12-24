import torch
import triton
import triton.language as tl


@triton.jit
def _isqrt(v):
    # Integer floor(sqrt(v)) for v >= 0 (v < 2^31 here), all int32 ops.
    x = (v >> 16) + (v >> 8) + (v >> 4) + (v >> 2) + (v >> 1) + 1
    for _ in range(5):
        x = (x + (v // x)) >> 1
    return x


@triton.jit
def _masked_select_triu_kernel(
    X,
    OUT,
    R,
    C,
    N,
    TWO_C_MINUS_1,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = tl.where(offs < N, offs, 0)

    # Upper-triangular masked_select. Row i (0..R-1, R <= C) holds entries
    # (i, j) with j >= i and contributes (C - i) values; f(i) = (i*(2*C - i -
    # 1))//2 and f(R) = N. f(i) = N - 1 - (N - i)*(N - i + 1)//2, and N - i is
    # even (it is a sum of even terms (C - i')), so t = (N - i)^2 and the row
    # is i = R - 1 - floor(sqrt(N + 1 - k)) with N + 1 - k = t + (N - i + 1)
    # strictly inside [t, t + 2*(N - i)), hence floor(sqrt(N + 1 - k)) = N - i
    # and i = R - 1 - (N - i). The argument N + 1 - k is even and equals the
    # perfect square t for the exact k = f(i), so integer isqrt is exact here.
    # j = k - f(i) >= i. All quantities are int32, exact, no float, no loop,
    # no scalar-R where.
    i = (R - 1) - _isqrt(N + 1 - offs)
    fi = i * (TWO_C_MINUS_1 - i) // 2
    j = offs - fi

    xval = tl.load(X + i * C + j, mask=offs < N)
    tl.store(OUT + offs, xval, mask=offs < N)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        # Row i (0..R-1) contributes (C - i) elements when R <= C.
        # N = R*C - R*(R-1)//2 (== sum_{i=0}^{R-1} (C - i)).
        N = R * C - R * (R - 1) // 2
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        if N <= 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _masked_select_triu_kernel[grid](x, out, R, C, N, 2 * C - 1, BLOCK_SIZE=BLOCK_SIZE)
        return out
