import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_ge_kernel(X, ADD, OUT, CMP_VAL,
                   MB, NB,
                   BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * MB + tl.arange(0, MB)
    offs_n = pid_n * NB + tl.arange(0, NB)
    offs_x = offs_m[:, None] * NB + offs_n[None, :]
    offs_a = offs_m[:, None] * NB + offs_n[None, :]
    xv = tl.load(X + offs_x)
    av = tl.load(ADD + offs_a)
    res = (xv + av) >= CMP_VAL
    tl.store(OUT + offs_x, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, addition_value, comparison_value):
        super().__init__()
        self.input_size = input_size
        self.addition_value = nn.Parameter(torch.randn(addition_value))
        self.comparison_value = comparison_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        MB = min(triton.next_power_of_2(M), 64)
        NB = min(triton.next_power_of_2(N), 64)
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        _add_ge_kernel[(M // MB, N // NB)](
            x, self.addition_value, out, float(self.comparison_value),
            MB, NB, BLOCK_SIZE=MB * NB)
        return out
