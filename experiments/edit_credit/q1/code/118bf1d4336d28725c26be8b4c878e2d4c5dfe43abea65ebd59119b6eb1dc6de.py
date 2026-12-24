import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(x):
    """
    GELU using tanh approximation:
    0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """
    c = 0.7978845608028654  # sqrt(2/pi)
    k = 0.044715
    x3 = x * x * x
    inner = c * (x + k * x3)
    # tanh via exp: tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
    # But for large |z|, exp(2z) overflows. Use the stable form.
    # tanh(z) = 1 - 2/(exp(2z)+1) for z > 0
    # tanh(z) = -1 + 2/(exp(-2z)+1) for z < 0
    # Simpler: use tl.tanh if available, otherwise compute manually
    tanh_val = tl.math.tanh(inner)
    return 0.5 * x * (1.0 + tanh_val)


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr, out_ptr,
    N, C, L,
    L_out,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)

    total_out = N * C * L_out
    mask = block_offsets < total_out

    # Decompose flat index into (n, c, o)
    n_idx = block_offsets // (C * L_out)
    remainder = block_offsets % (C * L_out)
    c_idx = remainder // L_out
    o_idx = remainder % L_out

    # Input positions for avgpool1d kernel_size=2, stride=2
    in_base = n_idx * (C * L) + c_idx * L
    pos0 = in_base + 2 * o_idx
    pos1 = in_base + 2 * o_idx + 1

    valid_in = (2 * o_idx + 1) < L
    mask_full = mask & valid_in

    x0 = tl.load(x_ptr + pos0, mask=mask_full, other=0.0)
    x1 = tl.load(x_ptr + pos1, mask=mask_full, other=0.0)

    # AvgPool1d: mean of pair
    avg = (x0 + x1) * 0.5

    # GELU (tanh approximation - matches NPU nn.GELU behavior)
    gelu_out = _gelu_tanh(avg)

    out_flat = block_offsets
    tl.store(out_ptr + out_flat, gelu_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        L_out = L // 2
        out = torch.empty((N, C, L_out), device=x.device, dtype=x.dtype)

        total_out = N * C * L_out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)

        _avgpool1d_gelu_kernel[grid](
            x, out,
            N, C, L, L_out,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
