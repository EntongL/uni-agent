import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)

    # Sum over dim 2 (K) for this row, producing [N]
    full_n = tl.arange(0, BLOCK_N)
    mask_n = full_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        mask_k = k_offs < K
        vals = tl.load(
            x_ptr + (row * N + full_n[:, None]) * K + k_offs[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc += tl.sum(vals, axis=1)

    # Softmax over N
    row_max = tl.max(acc)
    exp_vals = tl.exp(acc - row_max)
    denom = tl.sum(exp_vals)
    softmax_vals = exp_vals / denom

    # Tril: keep where col <= row
    out = tl.where(full_n <= row, softmax_vals, 0.0)
    tl.store(out_ptr + row * N + full_n, out, mask=mask_n)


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
            BLOCK_N=N, BLOCK_K=64,
        )
        return out
