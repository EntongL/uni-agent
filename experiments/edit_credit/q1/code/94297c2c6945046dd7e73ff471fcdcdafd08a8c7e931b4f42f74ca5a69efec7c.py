import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr,
    out_ptr,
    C, L_in, L_out,
    BLOCK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_l = tl.program_id(1)

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_l = offs_l < L_out

    # For each output column o, average x[2*o] and x[2*o+1]
    base = pid_c * L_in
    idx0 = 2 * offs_l
    idx1 = 2 * offs_l + 1

    v0 = tl.load(x_ptr + base + idx0, mask=mask_l, other=0.0)
    v1 = tl.load(x_ptr + base + idx1, mask=mask_l, other=0.0)

    avg = (v0 + v1) * 0.5

    # GELU tanh approximation (nn.GELU default uses 'none' which is exact erf-based)
    # nn.GELU() default approximation='none' -> exact: 0.5*x*(1+erf(x/sqrt(2)))
    # Use tanh approx for stability? Default is exact erf. Use tl.erf if available.
    sqrt_half = 0.7071067811865476
    gelu = 0.5 * avg * (1.0 + tl.erf(avg * sqrt_half))

    tl.store(out_ptr + pid_c * L_out + offs_l, gelu, mask=mask_l)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (N, C, L_in)
        N, C, L_in = x.shape
        L_out = L_in // 2
        x = x.contiguous()
        out = torch.empty((N, C, L_out), device=x.device, dtype=x.dtype)

        # Fuse N into batch: treat as (N*C, L). We'll loop over n by offsetting base.
        # Simpler: flatten N*C into first dim.
        x2d = x.view(N * C, L_in)
        out2d = out.view(N * C, L_out)

        BLOCK_L = 64
        grid = (N * C, triton.cdiv(L_out, BLOCK_L))
        _avgpool1d_gelu_kernel[grid](
            x2d, out2d,
            C, L_in, L_out,
            BLOCK_L=BLOCK_L,
        )
        return out
