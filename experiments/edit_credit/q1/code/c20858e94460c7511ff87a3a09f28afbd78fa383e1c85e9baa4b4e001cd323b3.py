import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _expf(x):
    # exp(x) via a power-of-two (NPU computes exp2 accurately), avoiding the
    # low-precision fp32 exp lowering on this hardware.
    return tl.exp2(x * 1.4426950408889634)


@triton.jit
def _any_gelu_kernel(X, BIAS, OUT,
                     in_features,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * in_features
    acc = tl.zeros((BLOCK,), dtype=tl.int8)
    for off in tl.range(0, in_features, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < in_features
        v = tl.load(base + idx, mask=m, other=0)
        acc = tl.maximum(acc, tl.where(v != 0, 1, 0).to(tl.int8))
    any_val = tl.max(acc, axis=0).to(tl.float64)
    b = tl.load(BIAS).to(tl.float64)
    x = any_val + b
    t = x * 0.707106781186547524400844362104849039284835913
    erf_t = tl.erf(t)
    out = x * 0.5 * (1.0 + erf_t)
    tl.store(OUT + row, out.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 1), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _any_gelu_kernel[(batch,)](
            x, self.bias, out,
            self.in_features,
            BLOCK=BLOCK,
        )
        return out
