import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_max_softplus_kernel(
    X_ptr, Y_ptr, numel,
    BLK: tl.constexpr,
):
    # Reference: y = softplus(max(x, 0)), softplus default threshold=20.
    # relu = max(x, 0) >= 0.  softplus(relu) = relu + log1p(exp(-relu)).
    # Since relu >= 0, log1p(exp(-relu)) = log(exp(-relu) + 1).
    # Use the numerically-stable identity: log1p(exp(-u)) = -softplus(-u)
    # = -(u<0 ? u + log1p(exp(u)) : log1p(exp(-u))). With u=relu>=0:
    #   term = log1p(exp(-relu)).
    # Compute exp(-relu) and use tl.log1p for the final log.
    base = tl.program_id(0) * BLK
    offs = base + tl.arange(0, BLK)
    mask = offs < numel
    x = tl.load(X_ptr + offs, mask=mask, other=0.0)
    relu = tl.maximum(x, 0.0)
    # exp(-relu) in [0, 1]; log1p(exp(-relu)) accurate via tl.log1p.
    term = tl.log1p(tl.exp(-relu))
    y = relu + term
    tl.store(Y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)

    def forward(self, x):
        x = self.linear1(x)
        out = torch.empty_like(x)
        numel = x.numel()
        BLK = 256
        grid = (triton.cdiv(numel, BLK),)
        _fused_max_softplus_kernel[grid](x, out, numel, BLK=BLK)
        return out
