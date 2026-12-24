import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_bias_kernel(X, Bias, Out, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    # torch.any(x, dim=1): True if any element in the row is nonzero.
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_cols
        v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum((v != 0).to(tl.int32), axis=0)
    anyv = (acc > 0).to(tl.float32)  # 1.0 / 0.0 (matches bool -> float cast)
    b = tl.load(Bias).to(tl.float32)
    v = anyv + b
    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2))), computed in fp32 for
    # maximum accuracy, then rounded to the output (bf16) dtype so the result
    # lands in the same quantization grid as the bf16 reference GELU.
    t = tl.erf(v * 0.7071067811865476)
    out = 0.5 * v * (1.0 + t)
    tl.store(Out + row, out.to(X.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty((batch, 1), device=x.device, dtype=x.dtype)
        _any_gelu_bias_kernel[(batch,)](x, self.bias, out, n_cols, BLOCK=1024)
        return out
