import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, M, N, K,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr):
    # X shape: (M, N, K). Sum over dim=K -> (M, N). softmax over last dim (N).
    # Then tril over the (M, N) matrix (row >= col kept).
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_M
    offs_m = m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # Sum over K for this block of m, all n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K):
        x = tl.load(X + (offs_m[:, None] * N + offs_n[None, :]) * K + k0,
                    mask=(offs_m[:, None] < M), other=0.0)
        acc += x

    # softmax over N (last dim)
    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    softmax = exp / denom[:, None]

    # tril: keep where m_idx >= n_idx
    tril_mask = (offs_m[:, None] >= offs_n[None, :])
    out = tl.where(tril_mask, softmax, 0.0)

    row_mask = offs_m[:, None] < M
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        out = torch.empty((x.shape[0], x.shape[1]), dtype=torch.float32,
                          device=x.device)
        M, N, K = x.shape
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=N,
            num_warps=4,
        )
        return out
