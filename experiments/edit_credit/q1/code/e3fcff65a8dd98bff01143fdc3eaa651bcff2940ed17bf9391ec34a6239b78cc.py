import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elementwise_tanh_gelu_kernel(x_ptr, out_ptr, N_TOTAL,
                                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_TOTAL
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # tanh
    t = tl.math.tanh(x)
    # gelu erf-based: 0.5 * x * (1 + erf(x / sqrt(2)))
    result = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        # GEMM via torch (uses NPU optimized GEMM)
        linear_out = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        out = torch.empty_like(linear_out)
        N_TOTAL = linear_out.numel()
        BLOCK = 1024
        grid = ((N_TOTAL + BLOCK - 1) // BLOCK,)
        _elementwise_tanh_gelu_kernel[grid](
            linear_out, out, N_TOTAL, BLOCK=BLOCK,
        )
        return out
