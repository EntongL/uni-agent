import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_row_std_kernel(X, Y, N, K, KS: tl.constexpr):
    # One program per input row (grid = N, small and <= 65535).
    # Load the whole row, apply ReLU, then compute the biased population
    # standard deviation across the row and store the single per-row scalar.
    pid = tl.program_id(0)
    if pid >= N:
        return

    k = tl.arange(0, KS)
    mask = k < K
    base = pid.to(tl.int64) * K + k
    v = tl.load(X + base, mask=mask, other=0.0)

    v = tl.maximum(v, tl.zeros_like(v))  # ReLU

    mean = tl.sum(v, 0) / K
    dv = v - mean
    var = tl.sum(dv * dv, 0) / K
    sd = tl.sqrt(var)

    tl.store(Y + pid, sd)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, K = x.shape
        y = torch.empty(N, 1, dtype=x.dtype, device=x.device)

        KS = triton.next_power_of_2(K)
        _relu_row_std_kernel[(N,)](x, y, N, K, KS=KS)
        return y
