import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_rows_kernel(X, T, N, BLOCK_SIZE: tl.constexpr):
    # Per-row expm1 stage: T[r] = expm1(X[r]) for each row r.
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask = offs_n < N
    xb = tl.load(X + r * N + offs_n, mask=mask)
    tl.store(T + r * N + offs_n, tl.exp(xb) - 1.0, mask=mask)


@triton.jit
def _gather_concat_kernel(SRC, OUT, B, N, BLOCK_SIZE: tl.constexpr):
    # Per-row identity concat: OUT[b] = SRC[b], preserving the (B, N) shape.
    b = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask = offs_n < N
    v = tl.load(SRC + b * N + offs_n, mask=mask)
    tl.store(OUT + b * N + offs_n, v, mask=mask)


def _next_pow2(n):
    return max(16, triton.next_power_of_2(n))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        t = torch.empty((B, N), dtype=x.dtype, device=x.device)
        _expm1_rows_kernel[(B,)](x, t, N, BLOCK_SIZE=_next_pow2(N))
        y = torch.empty((B, N), dtype=x.dtype, device=x.device)
        _gather_concat_kernel[(B,)](t, y, B, N, BLOCK_SIZE=_next_pow2(N))
        return [y[i] for i in range(B)]
