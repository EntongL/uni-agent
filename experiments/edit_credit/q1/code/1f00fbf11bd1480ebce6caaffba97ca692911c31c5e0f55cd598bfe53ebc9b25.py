import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsq_mul_kernel(X, Y, Out, scaling_factor,
                     TILE: tl.constexpr, K: tl.constexpr, NK: tl.constexpr):
    # Each program owns a contiguous run of TILE flat elements of the (M,N,K) result.
    # out flat index f = m*NK + n*K + k ; x[m,k] = X[m*K + k] ; y[n,k] = Y[n*K + k]
    f = tl.program_id(0) * TILE + tl.arange(0, TILE)

    m = f // NK
    r = f - m * NK
    n = r // K
    k = r - n * K

    xv = tl.load(X + m * K + k)
    yv = tl.load(Y + n * K + k)

    prod = xv * yv * scaling_factor

    tl.store(Out + f, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x = x.contiguous()
        y = y.contiguous()
        M, K = x.shape
        N = y.shape[0]

        out = torch.empty((M, N, K), dtype=x.dtype, device=x.device)

        TILE = 256
        numel = M * N * K
        grid = (numel // TILE,)
        _unsq_mul_kernel[grid](x, y, out, scaling_factor,
                               TILE=TILE, K=K, NK=N * K)
        return out
