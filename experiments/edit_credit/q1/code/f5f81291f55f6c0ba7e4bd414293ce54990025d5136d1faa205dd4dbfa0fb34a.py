import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(Xp, Op, N_IN, D, BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    # x shape (1, 2*D). Row 0. gate half = x[0, i], expert half = x[0, i + D]
    xv_g = tl.load(Xp + offs_i)            # x[0, i]
    xv_e = tl.load(Xp + (offs_i + D))      # x[0, i + D]
    dv = xv_g * tl.sigmoid(xv_e)           # GLU output[0, i]

    eq = (offs_i[:, None] == offs_j[None, :])
    val = tl.where(eq, dv[:, None], 0.0)

    op_ptrs = Op + offs_i[:, None] * D + offs_j[None, :]
    tl.store(op_ptrs, val)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        # x: (1, input_size) with input_size == 2*D
        N_IN = x.shape[1]
        D = N_IN // 2
        out = torch.empty((D, D), dtype=x.dtype, device=x.device)
        Xf = x.reshape(-1)  # row-major flatten; row 0 is first N_IN elements

        BLOCK_I = 64
        BLOCK_J = 64
        # single tile since D == 64; but keep general tiling
        grid = (triton.cdiv(D, BLOCK_I), triton.cdiv(D, BLOCK_J))
        _glu_diag_kernel[grid](Xf, out, N_IN, D, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
