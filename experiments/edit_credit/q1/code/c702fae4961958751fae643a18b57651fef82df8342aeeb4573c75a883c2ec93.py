import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsq_mul_kernel(Xp, Yp, Op,
                     M, N,
                     SCALE,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    mask = (rm[:, None] < M) & (rn[None, :] < N)

    xb = tl.load(Xp + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
    yb = tl.load(Yp + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)

    out = xb * yb * SCALE
    tl.store(Op + rm[:, None] * N + rn[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        M, N = x.shape
        scale = float(scaling_factor)

        # x.unsqueeze(dim) and y.unsqueeze(dim) broadcast-multiply along the
        # inserted axis; both operands share the (M, N) logical values.
        # Result shape = x.shape with one extra unit dim at position `dim`.
        out_shape = list(x.shape)
        out_shape.insert(dim, 1)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        if x.numel() == 0:
            return out

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _unsq_mul_kernel[grid](x, y, out, M, N, scale,
                               BM=BLOCK_M, BN=BLOCK_N)
        return out
