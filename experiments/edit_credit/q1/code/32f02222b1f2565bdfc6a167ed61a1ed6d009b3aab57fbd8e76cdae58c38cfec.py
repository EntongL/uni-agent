import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    # GELU(x^2) in the exact erf form: 0.5 * x2 * (1 + erf(x2 / sqrt(2))).
    # Everything stays in float32, the natively supported precision on this
    # NPU backend (float64 exp/erf hit an unsupported vbrc element type).
    rsqrt2 = 0.70710678118654752440
    for start in range(pid * BLOCK_SIZE, n_elements, num_blocks * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        x2 = x * x
        t = x2 * rsqrt2
        gelu = 0.5 * x2 * (1.0 + tl.erf(t))
        tl.store(y_ptr + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        _gelu_pow_kernel[(256,)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
