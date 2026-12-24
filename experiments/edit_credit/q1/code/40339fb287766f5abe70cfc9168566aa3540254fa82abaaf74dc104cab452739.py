import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr, B, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    offs_i = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    x2 = tl.load(x_ptr + b * (M * K) + offs_i[None, :] * K + offs_k[:, None])
    y2 = tl.load(y_ptr + b * (K * N) + offs_k[:, None] * N + offs_n[None, :])
    total = tl.sum(x2 * y2)
    tl.store(out_ptr + b, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        _bmm_sum_kernel[(B,)](x, y, out, B, M, K, N, BM=M, BK=K, BN=N)
        return out.sum()
