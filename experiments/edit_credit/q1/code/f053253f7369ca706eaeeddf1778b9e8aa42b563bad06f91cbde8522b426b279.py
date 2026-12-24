import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (identical to torch.nn.functional.selu / torch.special)
ALPHA: tl.constexpr = 1.6732632423543772848170429916717
SCALE: tl.constexpr = 1.0507009873554804934193349852946
LOG2E: tl.constexpr = 1.4426950408889634073599246810019


@triton.jit
def _selu_linear_rowmean_kernel(X, W, B, OUT,
                                N: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    xbase = X + row * K
    total = 0.0
    for n in range(0, N):
        acc = tl.load(B + n).to(tl.float32)
        for k in range(0, K):
            xv = tl.load(xbase + k).to(tl.float32)
            wv = tl.load(W + n * K + k).to(tl.float32)
            acc = acc + xv * wv
        ez = tl.exp2(acc * LOG2E)
        y = tl.where(acc > 0, SCALE * acc, ALPHA * (ez - 1.0))
        total = total + y
    tl.store(OUT + row, total / N)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        _selu_linear_rowmean_kernel[(M,)](
            x, w, b, out, N=N, K=K)
        return out
