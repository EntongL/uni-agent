import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(X, T1, OUT,
                        B, M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    x_ptrs = X + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    t1_ptrs = T1 + offs_m[:, None] * N + offs_n[None, :]

    x = tl.load(x_ptrs)
    t1 = tl.load(t1_ptrs)

    v = tl.minimum(x, t1)

    row_max = tl.max(v, axis=1)
    e = tl.exp(v - row_max[:, None])
    denom = tl.sum(e, axis=1)
    out = e / denom[:, None]

    out_ptrs = OUT + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _min_softmax_kernel[(M // BLOCK_M, B)](
            x, self.tensor1, out, B, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
