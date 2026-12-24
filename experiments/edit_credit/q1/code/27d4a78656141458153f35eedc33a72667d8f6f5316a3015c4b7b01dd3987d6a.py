import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_gelu_kernel(
    x_ptr,          # (N, C, L) contiguous fp32
    out_ptr,        # (N, C, L//2)
    L,              # runtime
    L_half,         # L // 2 runtime
    n_row,          # C
    BLOCK_ROW: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    t_start = tl.program_id(0) * BLOCK_T
    c_start = tl.program_id(1) * BLOCK_ROW

    offs_t = t_start + tl.arange(0, BLOCK_T)
    mask_t = offs_t < L_half
    row_lo = c_start
    row_hi = tl.minimum(c_start + BLOCK_ROW, n_row)

    for cb in tl.range(row_lo, row_hi):
        base_x = cb * L + 2 * offs_t
        xe = tl.load(x_ptr + base_x, mask=mask_t, other=0.0)
        xo = tl.load(x_ptr + base_x + 1, mask=mask_t, other=0.0)
        m = (xe + xo) * 0.5
        m3 = m * m * m
        th = tl.sigmoid(1.5957691216057308 * (m + 0.044715 * m3))
        y = 0.5 * m * (1.0 + th)
        tl.store(out_ptr + cb * L_half + offs_t, y, mask=mask_t)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        L_half = L // 2
        y = torch.empty(N, C, L_half, device=x.device, dtype=x.dtype)
        xp = x.view(N * C, L)
        yp = y.view(N * C, L_half)
        for n in range(N):
            offs_c = C * n + tl.arange(0, 1)
            _avgpool_gelu_kernel[(L_half + 255) // 256, 1](
                xp + C * L * n, yp + C * L_half * n,
                L=L, L_half=L_half, n_row=C,
                BLOCK_ROW=1, BLOCK_T=256,
            )
        return y
