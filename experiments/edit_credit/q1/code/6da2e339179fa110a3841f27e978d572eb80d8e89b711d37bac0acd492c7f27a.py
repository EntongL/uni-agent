import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, M, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N * K
    m = tl.full([1], float('inf'), dtype=tl.float32)
    for n in range(0, N, BLOCK_N):
        for k in range(0, K, BLOCK_K):
            offs_n = n + tl.arange(0, BLOCK_N)
            offs_k = k + tl.arange(0, BLOCK_K)
            mask = (offs_n < N) & (offs_k < K)
            vals = tl.load(base + (offs_n * K + offs_k)[None, :], mask=mask, other=float('inf'))
            m = tl.minimum(m, tl.min(vals))
    result = m * m
    tl.store(out_ptr + row, result)


def _run(x):
    x = x.contiguous()
    if x.dim() == 1:
        x = x.reshape(-1, 16, 5)
    M, N, K = x.shape
    out = torch.empty((M,), device=x.device, dtype=x.dtype)
    BLOCK_N = 16
    BLOCK_K = 5
    grid = (M,)
    _min_mul_kernel[grid](x, out, M, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run(x)
