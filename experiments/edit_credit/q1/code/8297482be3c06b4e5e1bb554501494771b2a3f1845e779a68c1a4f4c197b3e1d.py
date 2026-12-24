import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_fused_kernel(
    X, OUT,
    L, L_out,
    BLOCK_N: tl.constexpr,
):
    """Each program handles BLOCK_N output elements for one (n,c) row.
    Loads contiguous pairs from input for the avgpool."""
    pid_c = tl.program_id(0)
    pid_o = tl.program_id(1)

    # Output indices
    offs_out = pid_o * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_out = offs_out < L_out

    # Input indices: pairs (2*i, 2*i+1)
    # Load as a 2D block: [BLOCK_N, 2] from the flattened input row
    # base pointer for this row
    row_base = X + pid_c * L

    # Load x[2*i] and x[2*i+1] for i in offs_out
    idx_even = 2 * offs_out
    idx_odd = 2 * offs_out + 1

    xe = tl.load(row_base + idx_even, mask=mask_out, other=0.0)
    xo = tl.load(row_base + idx_odd, mask=mask_out, other=0.0)

    # AvgPool1d: average of pair
    avg = (xe + xo) * 0.5

    # GELU exact
    inv_sqrt_2 = 0.7071067811865476
    z = avg * inv_sqrt_2
    ez = tl.math.erf(z)
    result = 0.5 * avg * (1.0 + ez)

    out_row_base = OUT + pid_c * L_out
    tl.store(out_row_base + offs_out, result, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        L_out = L // 2
        out = torch.empty((N, C, L_out), dtype=x.dtype, device=x.device)

        BLOCK_N = 256
        total_rows = N * C
        grid = (total_rows, triton.cdiv(L_out, BLOCK_N))
        _avgpool1d_gelu_fused_kernel[grid](x, out, L, L_out, BLOCK_N=BLOCK_N)
        return out
