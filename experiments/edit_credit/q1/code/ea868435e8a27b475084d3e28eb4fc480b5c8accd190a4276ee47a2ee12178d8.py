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
    # promote to the output float dtype for the elementwise GELU.
    acc = tl.zeros((BLOCK,), dtype=tl.int16)
    for off in tl.range(0, in_features, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < in_features
        v = tl.load(base + idx, mask=m, other=0)
        acc = tl.maximum(acc, tl.where(v != 0, 1, 0).to(tl.int16))
    any_val = tl.max(acc, axis=0)

    # torch.any returns a bool tensor; bool + float32 promotes to float32,
    # and nn.GELU (default approximate='none') is the erf form, so do the
    # add and GELU in the output float dtype (float32 here).
    b = tl.load(BIAS).to(OUT.dtype.element_ty)
    x = any_val.to(OUT.dtype.element_ty) + b
    t = x * 0.707106781186547524400844362104849039284835913
    out = x * 0.5 * (1.0 + tl.erf(t))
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
