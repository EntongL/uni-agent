import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, M, K, N, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    mask_k = offs_k < K
    mask_n = offs_n < N
    row_min = tl.full([BLOCK_K], float('inf'), dtype=tl.float32)
    for m in range(0, M, BLOCK_M):
        offs_m = m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        ptr = X + (offs_m[:, None] * K + offs_k[None, :]) * N + offs_n[None, :]
        x = tl.load(ptr, mask=mask_m[:, None] & mask_k[None, :] & mask_n[None, :], other=float('inf'))
        row_min = tl.minimum(row_min, tl.min(x, axis=2))
    result = row_min * row_min
    tl.store(Out + offs_k, result, mask=mask_k)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            batch, m, k, n = shape
        elif x.dim() == 3:
            batch, m, k = shape
            n = 1
        else:
            batch = 1
            m, k, n = shape
        out = torch.empty((batch, m), device=x.device, dtype=torch.float32)
        grid = (batch,)
        _min_mul_kernel[grid](
            x, out, m, k, n,
            BLOCK_M=32, BLOCK_K=16, BLOCK_N=16,
        )
        return out
