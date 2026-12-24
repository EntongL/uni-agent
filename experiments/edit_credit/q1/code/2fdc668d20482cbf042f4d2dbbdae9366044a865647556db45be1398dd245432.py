import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    x2 = tl.load(x_ptr + pid * M * K + tl.arange(0, BM)[:, None] * K + tl.arange(0, BK)[None, :])
    y2 = tl.load(y_ptr + pid * K * N + tl.arange(0, BK)[:, None] * N + tl.arange(0, BN)[None, :])
    prod = x2 @ y2
    tl.store(out_ptr, tl.sum(prod))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _bmm_sum_kernel[(B,)](x, y, out, M, K, N, BM=M, BK=K, BN=N)
        return out
