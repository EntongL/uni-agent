import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    # One program per block of columns. For each row r in [0, M), accumulate the
    # running product across the block of columns and store.
    # acc starts at 1.0 so the first row yields 1.0 * x[0] == x[0] (correct cumprod seed).
    pid_n = tl.program_id(0)
    n_start = pid_n * BLOCK_N
    n_offsets = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < N

    acc = tl.full((BLOCK_N,), 1.0, dtype=X.dtype.element_ty)

    for r in range(0, M):
        ptr = X + r * N + n_offsets
        val = tl.load(ptr, mask=n_mask, other=1.0)
        acc = acc * val
        out_ptr = Out + r * N + n_offsets
        tl.store(out_ptr, acc, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_N = max(triton.next_power_of_2(N), 2)

        grid = (triton.cdiv(N, BLOCK_N),)
        _cumprod_dim0_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
