import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gelu_kernel(
    x_ptr, out_ptr,
    N,  # total number of elements
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    t = tl.math.tanh(x)
    gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))
    tl.store(out_ptr + off, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        # Use native linear (matches reference GEMM exactly)
        linear_out = self.linear(x)
        # Apply tanh + gelu in Triton
        out = torch.empty_like(linear_out)
        N = linear_out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _tanh_gelu_kernel[grid](
            linear_out, out, N, BLOCK=BLOCK,
        )
        return out
