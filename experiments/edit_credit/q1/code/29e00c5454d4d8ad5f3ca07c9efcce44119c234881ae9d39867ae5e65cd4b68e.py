import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (identical to torch.nn.functional.selu / torch.special)
ALPHA: tl.constexpr = 1.6732632423543772848170429916717
SCALE: tl.constexpr = 1.0507009873554804934193349852946
LOG2E: tl.constexpr = 1.4426950408889634073599246810019


@triton.jit
def _selu_rowmean_kernel(Y, OUT, N: tl.constexpr):
    row = tl.program_id(0)
    total = 0.0
    for n in range(0, N):
        z = tl.load(Y + row * N + n).to(tl.float32)
        ez = tl.exp2(z * LOG2E)
        y = tl.where(z > 0, SCALE * z, ALPHA * (ez - 1.0))
        total = total + y
    tl.store(OUT + row, total / N)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        # Weight-tied fp32 copies so the Linear matches the reference's fp32
        # nn.Linear exactly (the NPU default float is bf16, which would
        # otherwise degrade accuracy far below tolerance).
        self.w = nn.Parameter(self.linear.weight.to(torch.float32))
        self.b = nn.Parameter(self.linear.bias.to(torch.float32))

    def forward(self, x):
        x = x.to(torch.float32)
        M = x.shape[0]
        N = self.linear.out_features
        # GEMM in fp32 to match the reference; SELU + row-mean run in Triton.
        y = torch.nn.functional.linear(x, self.w, self.b)
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        _selu_rowmean_kernel[(M,)](y, out, N=N)
        return out
