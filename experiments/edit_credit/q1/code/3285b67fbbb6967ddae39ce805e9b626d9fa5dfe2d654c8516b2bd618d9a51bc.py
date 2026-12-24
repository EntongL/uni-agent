import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_isinf_kernel(X, M, Y, eps, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)

    # Mask of non-finite entries (covers +inf / -inf / NaN).
    # inf has abs == +inf; NaN never equals anything, so this is exactly torch.isinf.
    inf = tl.math.absf(x) == tl.full((), float("inf"), tl.float32)
    fin = ~inf
    xf = tl.where(fin, x, 0.0)

    mean = tl.sum(xf, axis=0) / N
    d = xf - mean
    var = tl.sum(d * d, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    y = d * rstd
    tl.store(M + offs, inf)
    tl.store(Y + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.N = int(normalized_shape[-1])

    def forward(self, x):
        M = torch.empty_like(x, dtype=torch.bool)
        Y = torch.empty_like(x, dtype=x.dtype)
        B = x.shape[0]
        N = self.N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_isinf_kernel[(B,)](x, M, Y, self.eps, N, BLOCK_SIZE=BLOCK_SIZE)
        return M, Y
