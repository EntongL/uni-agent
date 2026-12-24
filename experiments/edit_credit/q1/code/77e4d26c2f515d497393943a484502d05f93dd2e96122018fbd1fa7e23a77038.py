import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gelu_kernel(x_ptr, out_ptr, N_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # tanh
    t = tl.math.tanh(x)
    # gelu using tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # sqrt(2/pi) = 0.7978845608028654
    # 0.044715 = sqrt(2/pi) * 0.044715... actually the standard coeff is 0.044715
    coeff = 0.7978845608028654
    inner = coeff * (t + 0.044715 * t * t * t)
    result = 0.5 * t * (1 + tl.math.tanh(inner))
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        linear_out = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        out = torch.empty_like(linear_out)
        N_elements = linear_out.numel()
        BLOCK_SIZE = 1024
        grid = ((N_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _tanh_gelu_kernel[grid](
            linear_out, out, N_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
