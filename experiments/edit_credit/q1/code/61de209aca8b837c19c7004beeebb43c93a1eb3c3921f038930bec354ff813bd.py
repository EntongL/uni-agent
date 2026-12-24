import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gelu_kernel(X, Out, N_ELEMENTS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMENTS
    x = tl.load(X + offs, mask=mask, other=0.0)
    # tanh
    x = tl.math.tanh(x)
    # gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
    result = 0.5 * x * (1 + tl.math.erf(x / tl.sqrt(2.0)))
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)
        self.input_features = input_features

    def forward(self, x):
        # Linear layer using torch (standard nn.Linear)
        linear_out = self.linear(x)
        # tanh + gelu in Triton
        out = torch.empty_like(linear_out)
        N_ELEMENTS = linear_out.numel()
        BLOCK = 1024
        grid = ((N_ELEMENTS + BLOCK - 1) // BLOCK,)
        _tanh_gelu_kernel[grid](
            linear_out, out, N_ELEMENTS,
            BLOCK=BLOCK,
        )
        return out
