import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr, out_ptr,
    N, C, L,  # input spatial dims: N, C, L (L is the length dim)
    L_out,    # output length = L // 2
    BLOCK_SIZE: tl.constexpr,
):
    """
    Each program handles a tile of output elements along the flattened (N*C*L_out) space.
    For output index (n, c, o), the avgpool1d value = (x[n,c,2*o] + x[n,c,2*o+1]) / 2
    Then apply GELU: 0.5 * v * (1 + erf(v / sqrt(2)))
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # Total output elements
    total_out = N * C * L_out

    mask = block_offsets < total_out

    # Decompose flat index into (n, c, o)
    # flat = n * (C * L_out) + c * L_out + o
    n_idx = block_offsets // (C * L_out)
    remainder = block_offsets % (C * L_out)
    c_idx = remainder // L_out
    o_idx = remainder % L_out

    # Input positions: 2*o and 2*o+1
    in_base = n_idx * (C * L) + c_idx * L
    pos0 = in_base + 2 * o_idx
    pos1 = in_base + 2 * o_idx + 1

    # Mask for valid input positions (both 2*o and 2*o+1 must be < L)
    valid_in = (2 * o_idx + 1) < L
    mask_full = mask & valid_in

    x0 = tl.load(x_ptr + pos0, mask=mask_full, other=0.0)
    x1 = tl.load(x_ptr + pos1, mask=mask_full, other=0.0)

    # AvgPool1d: average of the two
    avg = (x0 + x1) * 0.5

    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Use the tanh approximation? No, reference uses nn.GELU() which is exact erf-based.
    # Triton has tl.erf
    sqrt2 = tl.sqrt(2.0)
    erf_val = tl.erf(avg / sqrt2)
    gelu_out = 0.5 * avg * (1.0 + erf_val)

    # Output flat index = same as block_offsets since output shape is (N, C, L_out)
    out_flat = n_idx * (C * L_out) + c_idx * L_out + o_idx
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
