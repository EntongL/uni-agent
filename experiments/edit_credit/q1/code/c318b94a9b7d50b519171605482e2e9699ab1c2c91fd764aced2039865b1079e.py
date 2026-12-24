import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gelu_kernel(YP, OP, numel,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    y = tl.load(YP + offs, mask=mask, other=0.0).to(tl.float32)

    # tanh(y) = (e^{2y} - 1) / (e^{2y} + 1), computed in fp32.
    LOG2E = 1.4426950408889634
    e = tl.exp2(2.0 * y * LOG2E)
    t = (e - 1.0) / (e + 1.0)

    # gelu(t) = 0.5 * t * (1 + erf(t / sqrt(2)))
    gelu = 0.5 * t * (1.0 + tl.erf(t * 0.70710678118654752))

    tl.store(OP + offs, gelu.to(OP.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)
        self.input_features = input_features

    def forward(self, x):
        # Linear projection uses the module's (harness-provided) nn.Linear
        # weights/bias via the framework's exact matmul path.
        y = self.linear(x)

        out = torch.empty_like(y)
        numel = y.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _tanh_gelu_kernel[grid](y, out, numel, BLOCK=BLOCK)
        return out
