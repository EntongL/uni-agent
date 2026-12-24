import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, BIAS, OUT,
                     in_features,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * in_features

    # Row-wise torch.any: 1 if any element in the row is non-zero, else 0.
    # Accumulate in a 16-bit integer (supported by the HIR add ops), then
    # promote to the output float dtype (float32) for the GELU math.
    acc = tl.zeros((BLOCK,), dtype=tl.int16)
    for off in tl.range(0, in_features, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < in_features
        v = tl.load(base + idx, mask=m, other=0)
        acc = tl.maximum(acc, tl.where(v != 0, 1, 0).to(tl.int16))
    any_val = tl.max(acc, axis=0)

    # GELU(x) = 0.5*x*(1 + erf(x/sqrt(2)))  (nn.GELU, approximate='none').
    # The hardware rejects 64-bit float arithmetic (vadd/vmul) and its 32-bit
    # float is low-precision, so the whole expression is evaluated in float32.
    # The erf uses the same fp32 erf lowering as the torch reference, and the
    # leading 0.5*x is rounded once (precomputed) to minimise fp32 error.
    b = tl.load(BIAS).to(OUT.dtype.element_ty)
    x = any_val.to(OUT.dtype.element_ty) + b

    c = 0.5 * x
    erf_t = tl.erf(x * 0.707106781186547524400844362104849039284835913)
    out = c * (1.0 + erf_t)
    tl.store(OUT + row, out)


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
