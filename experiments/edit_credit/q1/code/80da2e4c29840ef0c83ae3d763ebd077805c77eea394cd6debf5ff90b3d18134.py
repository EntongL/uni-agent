import torch
import triton
import triton.language as tl


@triton.jit
def _isqrt(v):
    # Integer floor(sqrt(v)) for v >= 0 (v fits in int32, < 2^31 here).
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
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    offs = tl.where(mask, offs, 0)

    # Row i (0..R-1) contributes (C - i) elements (R <= C); row i spans flat
    # [f(i), f(i+1)) with f(i) = i*(2*C - i - 1)//2, f(R) = N. For flat index
    # k in [0, N-1], i = f^{-1}(k) is the unique row with f(i) <= k < f(i+1),
    # equivalently i = floor(sqrt(2*(N - k))) (exact integer inversion of the
    # f-sum). j = k - f(i) >= i, so element (i, j) is in the upper triangle.
    t = 2 * (N - offs)
    m = _isqrt(t)
    i = m + (t - m * m >= 1)
    fi = (i * (2 * C - i - 1)) // 2
    j = offs - fi

    xval = tl.load(X + i * C + j, mask=mask)
    tl.store(OUT + offs, xval, mask=mask)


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
        _masked_select_triu_kernel[grid](x, out, R, C, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
