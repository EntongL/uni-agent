import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_reduce_kernel(X, Out,
                       in_features,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * in_features

    any_nonzero = tl.zeros((), dtype=tl.int32)
    for start in tl.range(0, in_features, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(base + offs, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.int32)
        any_nonzero += tl.sum(nz, axis=0)

    any_val = tl.where(any_nonzero > 0, 1.0, 0.0)
    tl.store(Out + row, any_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))
        self.in_features = in_features

    def forward(self, x):
        B = x.shape[0]
        indicator = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _any_reduce_kernel[(B,)](
            x, indicator,
            self.in_features,
            BLOCK=BLOCK,
        )
        # Finish the affine + GELU step with the exact reference math.
        # nn.GELU (default "erf") == 0.5 * x * (1 + erf(x / sqrt(2))); the
        # reference computes torch.erf on the same device, so reusing torch.erf
        # here is bit-identical to the reference GELU.
        x = indicator + self.bias
        out = 0.5 * x * (1.0 + torch.erf(x / 2.0 ** 0.5))
        return out
