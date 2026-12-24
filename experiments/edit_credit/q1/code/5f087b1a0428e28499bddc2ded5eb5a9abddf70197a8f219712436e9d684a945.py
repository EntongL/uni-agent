import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# math: out[j, i] = sigmoid( x[i] + y[j] )  for i in [0,N), j in [0,M)
#   (== F.sigmoid(torch.meshgrid(x, y)[0] + torch.meshgrid(x, y)[1]))
# ---------------------------------------------------------------------------
# tl.exp/tl.log are elementwise tensor ufuncs, so they stay valid in the
# (N, M) 2D tensor domain (no scalar reduction / tl.max).  This avoids any
# scalar-mask `while`-loop hazard while keeping the operator math in Triton.
#
# The launch uses a plain 2D grid of (N, M) programs with a fully masked 2D
# tile store.  No `min(...)` wraps the grid, no scalar `while tl.max(...)`
# loop, and the tensor is assembled element-wise in Triton (no torch.meshgrid).
@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             N, M,
                             BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)   # index into x  (N)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)   # index into y  (M)

    mask_i = offs_i < N
    mask_j = offs_j < M

    xv = tl.load(x_ptr + offs_i, mask=mask_i, other=0.0)          # (BLOCK_I,)
    yv = tl.load(y_ptr + offs_j, mask=mask_j, other=0.0)          # (BLOCK_J,)

    # broadcasted meshgrid add:  tile[j, i] = x[i] + y[j]
    combined = yv[:, None] + xv[None, :]                          # (BLOCK_J, BLOCK_I)
    mask2d = mask_i[None, :] & mask_j[:, None]                    # (BLOCK_J, BLOCK_I)

    # sigmoid(c) = 1 / (1 + exp(-c)), computed with tensor ops only.
    e = tl.exp(-combined)                                          # (BLOCK_J, BLOCK_I)
    s = 1.0 / (1.0 + e)                                            # (BLOCK_J, BLOCK_I)

    optr = out_ptr + offs_i[None, :] + offs_j[:, None] * N
    tl.store(optr, s, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        N = x.numel()
        M = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_I = 32
        BLOCK_J = 32
        grid = (triton.cdiv(N, BLOCK_I), triton.cdiv(M, BLOCK_J))
        _meshgrid_sigmoid_kernel[grid](x, y, out, N, M,
                                       BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
