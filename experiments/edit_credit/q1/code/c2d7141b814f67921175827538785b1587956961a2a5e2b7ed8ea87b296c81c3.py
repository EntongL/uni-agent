import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_hardswish_kernel_tanh(X_ptr, OUT_ptr, n_elements,
                                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c_sqrt2_over_pi = 0.7978845608028654
    c_0044715 = 0.044715
    x_cube = x * x * x
    inner = c_sqrt2_over_pi * (x + c_0044715 * x_cube)
    tanh_inner = tl.math.tanh(inner)
    gelu_out = 0.5 * x * (1.0 + tanh_inner)

    # Hardswish: x * relu6(x + 3) / 6
    relu6 = tl.maximum(tl.minimum(gelu_out + 3.0, 6.0), 0.0)
    hardswish_out = gelu_out * relu6 / 6.0

    tl.store(OUT_ptr + offsets, hardswish_out, mask=mask)


@triton.jit
def _gelu_hardswish_kernel_erf(X_ptr, OUT_ptr, n_elements,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Use higher precision: compute in float64 then cast back? No, let's try splitting.
    # Actually let's use the identity with more careful computation
    inv_sqrt2 = 0.7071067811865476
    x_scaled = x * inv_sqrt2
    # Use tl.math.erf which should be accurate
    erf_val = tl.math.erf(x_scaled)
    gelu_out = 0.5 * x * (1.0 + erf_val)

    # Hardswish: x * relu6(x + 3) / 6
    relu6 = tl.maximum(tl.minimum(gelu_out + 3.0, 6.0), 0.0)
    hardswish_out = gelu_out * relu6 / 6.0

    tl.store(OUT_ptr + offsets, hardswish_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        # Use tanh approximation which may better match NPU's GELU implementation
        _gelu_hardswish_kernel_tanh[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(x_shape)
