import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(X, T1, OUT,
                        B, M, N,
                        BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    pid_n = pid % N
    pid_b = pid // N

    offs_m = tl.arange(0, BLOCK_M)
    mask = offs_m < M

    # x[b, m, n]
    x_ptrs = X + pid_b * M * N + offs_m * N + pid_n
    # t1[m, n]
    t1_ptrs = T1 + offs_m * N + pid_n

    x = tl.load(x_ptrs, mask=mask, other=float('-inf'))
    t1 = tl.load(t1_ptrs, mask=mask, other=float('-inf'))

    v = tl.minimum(x, t1)

    row_max = tl.max(v, axis=0)
    e = tl.exp(v - row_max)
    denom = tl.sum(e, axis=0)
    out = e / denom

    out_ptrs = OUT + pid_b * M * N + offs_m * N + pid_n
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        grid = (B * N,)
        _min_softmax_kernel[grid](
            x, self.tensor1, out, B, M, N,
            BLOCK_M=BLOCK_M,
        )
        return out
