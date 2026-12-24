import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X_ptr, OUT_ptr, M, N, K, BLOCK_SIZE: tl.constexpr):
    """Compute mean of diagonal elements of an MxN matrix.
    Grid: (num_blocks,) where num_blocks = cdiv(K, BLOCK_SIZE)
    Each block handles BLOCK_SIZE diagonal elements, uses atomic_add for partial sum.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    # Diagonal element x[i, i] at flat offset i * N + i
    diag_ptrs = X_ptr + offs * (N + 1)
    vals = tl.load(diag_ptrs, mask=mask, other=0.0)
    partial_sum = tl.sum(vals, axis=0)
    tl.atomic_add(OUT_ptr, partial_sum)


@triton.jit
def _divide_kernel(SUM_ptr, OUT_ptr, K):
    s = tl.load(SUM_ptr)
    r = s / K
    tl.store(OUT_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        K = min(M, N)
        if K == 0:
            return torch.tensor(float('nan'), device=x.device, dtype=x.dtype)

        # Ensure at least 2 for BLOCK_SIZE power of 2
        BLOCK_SIZE = max(triton.next_power_of_2(K), 2)
        num_blocks = triton.cdiv(K, BLOCK_SIZE)

        # Accumulator for sum (zero-initialized)
        acc = torch.zeros(1, device=x.device, dtype=x.dtype)
        # Final output scalar
        out = torch.empty(1, device=x.device, dtype=x.dtype)

        _diag_mean_kernel[(num_blocks,)](x, acc, M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        _divide_kernel[(1,)](acc, out, K)

        return out[0]
