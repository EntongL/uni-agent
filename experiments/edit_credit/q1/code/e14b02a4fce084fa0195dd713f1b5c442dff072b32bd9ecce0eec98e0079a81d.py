import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    X,              # pointer to input (B, N)
    W,              # pointer to weight (N,)
    B,              # pointer to bias (N,)
    Y,              # pointer to output (B, N)
    N,              # normalized length (last dim)
    eps,
    BLOCK_SIZE_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    base = X + row * N
    mask = tl.arange(0, BLOCK_SIZE_N)[None, :]  # not used; we process full row

    # Load full row for reduction
    offs = tl.arange(0, BLOCK_SIZE_N)
    x = tl.load(base + offs)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    # elementwise apply on this block
    w = tl.load(W + cols)
    b = tl.load(B + cols)
    y = (tl.load(base + cols) - mean) * rstd * w + b
    tl.store(Y + row * N + cols, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            N = int(normalized_shape[-1])
        else:
            N = int(normalized_shape)
        self.N = N
        # Match nn.LayerNorm default params
        self.weight = nn.Parameter(torch.ones(N))
        self.bias = nn.Parameter(torch.zeros(N))
        self.eps = 1e-5

    def forward(self, x):
        X = x.contiguous()
        Bdim = X.numel() // self.N
        Y = torch.empty_like(X)
        N = self.N
        # choose block size as power of two >= N
        BLOCK_SIZE_N = triton.next_power_of_2(N)
        num_col_blocks = N // BLOCK_SIZE_N  # == 1 since N is pow2 typically
        # grid: (rows, col_blocks)
        if num_col_blocks <= 1:
            # full-row kernel where BLOCK covers whole N
            _ln_full_row[(Bdim,)](X, self.weight, self.bias, Y, N, self.eps,
                                  BLOCK_SIZE_N=N)
        else:
            _layer_norm_kernel[(Bdim, num_col_blocks)](
                X, self.weight, self.bias, Y, N, self.eps, BLOCK_SIZE_N=BLOCK_SIZE_N)
        return Y


# Full-row kernel: BLOCK_SIZE_N == N exactly, single block per row.
@triton.jit
def _ln_full_row(
    X, W, Bp, Y,
    N, eps,
    BLOCK_SIZE_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE_N)
    base = X + row * N
    x = tl.load(base + offs)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs)
    b = tl.load(Bp + offs)
    y = xc * rstd * w + b
    tl.store(Y + row * N + offs, y)
