import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr, B, M, K, N,
                    BK: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    xk = tl.load(x_ptr + pid * M * K + offs_k)
    acc = tl.sum(xk) * tl.sum(tl.load(y_ptr + pid * K * N + offs_k[:, None] * N + offs_n[None, :]))
    tl.store(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _bmm_sum_kernel[(B,)](x, y, out, B, M, K, N, BK=K, BN=N)
        return out
