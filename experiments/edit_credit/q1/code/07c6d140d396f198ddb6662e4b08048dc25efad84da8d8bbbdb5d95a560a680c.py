import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cb = tl.program_id(1)
    col = cb * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = col < N

    base = X + col  # X is 2D [M, N]; row-major
    # Inclusive prefix sum over the row dimension, applied per column.
    # Load the whole column segment and use tl.cumsum.
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in tl.range(0, row + 1):
        x = tl.load(base + r * N, mask=col_mask, other=0.0)
        acc += tl.log(x)
    tl.store(Out + row * N + col, acc, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (M, triton.cdiv(N, BLOCK_N))
        _log_cumsum_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
