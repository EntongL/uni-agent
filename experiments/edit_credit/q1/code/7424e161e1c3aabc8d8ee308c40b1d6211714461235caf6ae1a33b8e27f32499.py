import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(
    x_ptr,          # (1, input_size) float32
    out_ptr,        # (N, N) float32, N = input_size // 2
    N,              # half width (diag length)
    FULL,           # input_size (2*N)
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    ri = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    rj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = ri < N
    mask_j = rj < N
    mask2d = mask_i[:, None] & mask_j[None, :]

    # diag value d[i] = x[0, i] * sigmoid(x[0, i + N])   for i in [0, N)
    # only needed when i == j
    on_diag = (ri == rj)  # (BI, BJ)

    # load x[0, i] and x[0, i+N] along the i axis (BI,)
    xi = tl.load(x_ptr + ri, mask=mask_i, other=0.0)
    xg = tl.load(x_ptr + ri + N, mask=mask_i, other=0.0)
    diagv = xi * tl.sigmoid(xg)  # (BI,)

    # out[i, j] = diagv[i] if i == j else 0
    val = tl.where(on_diag, diagv[:, None], 0.0)
    val = tl.broadcast_to(val, (BLOCK_I, BLOCK_J))

    out_off = (ri[:, None] * N) + rj[None, :]
    tl.store(out_ptr + out_off, val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.N = input_size // 2

    def forward(self, x):
        x = x.contiguous()
        N = self.N
        FULL = self.input_size
        out = torch.empty((N, N), device=x.device, dtype=x.dtype)

        BLOCK_I = 64
        BLOCK_J = 64
        # pad N up to multiple of block for grid math (N is already 64 here)
        grid = (triton.cdiv(N, BLOCK_I), triton.cdiv(N, BLOCK_J))
        _glu_diag_kernel[grid](x, out, N, FULL, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
