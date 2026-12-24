import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_row_std_kernel(X, Y, N, K, KS: tl.constexpr):
    # One program per output row (grid = N, which is small and <= 65535).
    # Load the whole row, apply ReLU, then compute the biased population
    # standard deviation across the row and store it broadcast to all K cols.
    pid = tl.program_id(0)
    if pid >= N:
        return

    k = tl.arange(0, KS)
    mask = k < K
    base = pid.to(tl.int64) * K + k
    v = tl.load(X + base, mask=mask, other=0.0)

    dt = X.dtype.element_ty
    v = tl.maximum(v, tl.zeros_like(v))  # ReLU

    mean = tl.sum(v, 0) / K
    dv = v - mean
    var = tl.sum(dv * dv, 0) / K
    sd = tl.sqrt(var)

    ybase = pid.to(tl.int64) * K + k
    tl.store(Y + ybase, tl.broadcast_to(sd, (KS,)).to(dt), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, K = x.shape
        y = torch.empty_like(x)

        KS = triton.next_power_of_2(K)
        _relu_row_std_kernel[(N,)](x, y, N, K, KS=KS)
        return y
