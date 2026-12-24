import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // (N // BLOCK_N)
    col_block = pid % (N // BLOCK_N)

    # Sum over dim 2 (K), producing [M, N]
    offs_m = row
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = col_block * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + offs_k
        mask_k = k_offs < K
        vals = tl.load(
            x_ptr + (offs_m * N + offs_n[:, None]) * K + k_offs[None, :],
            mask=mask_k[None, :],
            other=0.0,
        )
        acc += tl.sum(vals, axis=1)

    # Softmax over N (dim -1 of the [M, N] result)
    row_sum = tl.zeros((N,), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N
        v = tl.load(
            x_ptr + (offs_m * N + n_offs) * K,
            mask=mask_n,
            other=float('-inf'),
        )
        row_sum += tl.where(mask_n, v, float('-inf'))
    # We need the full row for softmax; recompute properly:
    # Load entire row [N]
    full_n = tl.arange(0, N)
    row_vals = tl.load(x_ptr + (offs_m * N + full_n) * K)
    row_max = tl.max(row_vals)
    exp_vals = tl.exp(row_vals - row_max)
    denom = tl.sum(exp_vals)
    softmax_vals = exp_vals / denom

    # Tril: keep where col <= row
    out = tl.where(full_n <= row, softmax_vals, 0.0)
    tl.store(out_ptr + offs_m * N + full_n, out)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        _sum_softmax_tril_kernel[(M,)](
            x, out, M, N, K,
            BLOCK_M=1, BLOCK_N=N, BLOCK_K=64,
        )
        return out
