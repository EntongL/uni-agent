import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_hardswish_kernel_v2(X_ptr, OUT_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # Implement GELU using only basic ops + exp to avoid potentially inaccurate tl.math.erf
    # GELU(x) = 0.5*x*(1+erf(x/sqrt(2)))
    # We'll use the Hart (1968) rational approximation for erf which is accurate to ~1e-8
    # But first, let's try a different decomposition:
    # For the range of x/sqrt(2) that matters (roughly -3 to 3 for N(0,1) inputs),
    # we can use a minimax polynomial.

    # Actually, let's try: maybe the NPU torch GELU uses the tanh approximation
    # GELU_tanh(x) = 0.5*x*(1+tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
    # Let's compute BOTH and see which matches by trying tanh version

    # tanh GELU approach:
    # sqrt(2/pi) = 0.7978845608028654
    # 0.044715 = 0.044714999...
    _sqrt_2_over_pi = 0.7978845608028654
    _0044715 = 0.044715

    x3 = x * x * x
    inner_tanh = _sqrt_2_over_pi * (x + _0044715 * x3)
    # tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
    two_z = 2.0 * inner_tanh
    exp_two_z = tl.exp(two_z)
    tanh_val = (exp_two_z - 1.0) / (exp_two_z + 1.0)
    gelu_tanh = 0.5 * x * (1.0 + tanh_val)

    # Hardswish: x * relu6(x + 3) / 6
    shifted = gelu_tanh + 3.0
    clamped = tl.minimum(tl.maximum(shifted, 0.0), 6.0)
    out = gelu_tanh * clamped / 6.0

    tl.store(OUT_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.reshape(-1).contiguous()
        n_elements = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=x_flat.dtype, device=x_flat.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _gelu_hardswish_kernel_v2[grid](x_flat, out, n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
