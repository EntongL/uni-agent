import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    # X is (M, N, K), sum over dim 2 (K)
    # index = (m * N + n) * K + k
    idx = (offs_m[:, None, None] * N + offs_n[None, :, None]) * K + offs_k[None, None, :]
    x = tl.load(X + idx,
                mask=mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :], other=0.0)
    s = tl.sum(x, axis=2)  # shape (BLOCK_M, BLOCK_N)
    # softmax over dim -1 (the N axis, axis=1)
    e = tl.exp(s - tl.max(s, axis=1, keep_dims=True))
    out = e / tl.sum(e, axis=1, keep_dims=True)
    # tril: keep where row >= col (m >= n)
    out = tl.where(offs_m[:, None] >= offs_n[None, :], out, 0.0)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _sum_softmax_tril_kernel[(1,)](
            x, out, M, N, K,
            BLOCK_M=triton.next_power_of_2(M),
            BLOCK_N=triton.next_power_of_2(N),
            BLOCK_K=triton.next_power_of_2(K),
        )
        return out
