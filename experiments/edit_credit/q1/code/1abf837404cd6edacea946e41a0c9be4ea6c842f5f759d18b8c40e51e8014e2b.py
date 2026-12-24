import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_ge_kernel(X, ADD, OUT, CMP_VAL,
                   M, N,
                   BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    xv = tl.load(X + offs, mask=mask)
    av = tl.load(ADD + offs, mask=mask)
    res = (xv + av) >= CMP_VAL
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, addition_value, comparison_value):
        super().__init__()
        self.input_size = input_size
        self.addition_value = nn.Parameter(torch.randn(addition_value))
        self.comparison_value = comparison_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        _add_ge_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, self.addition_value, out, float(self.comparison_value),
            M, N, BM=BM, BN=BN)
        return out
