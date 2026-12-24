import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsq_mul_kernel(X, Y, Out, scaling,
                     B, J,
                     x_stride_b, x_stride_j,
                     y_stride_b, y_stride_j,
                     o_stride_b, o_stride_i, o_stride_j,
                     BLK_B: tl.constexpr, BLK_J: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_b = pid_b * BLK_B + tl.arange(0, BLK_B)
    offs_j = pid_j * BLK_J + tl.arange(0, BLK_J)

    mask_b = offs_b < B
    mask_j = offs_j < J
    mask = mask_b[:, None] & mask_j[None, :]

    x_ptrs = X + offs_b[:, None] * x_stride_b + offs_j[None, :] * x_stride_j
    y_ptrs = Y + offs_b[:, None] * y_stride_b + offs_j[None, :] * y_stride_j

    x = tl.load(x_ptrs, mask=mask, other=0.0)
    y = tl.load(y_ptrs, mask=mask, other=0.0)

    res = x * y * scaling

    out_ptrs = Out + offs_b[:, None] * o_stride_b \
        + offs_j[None, :] * o_stride_j
    # middle dim is size 1, its stride term is 0
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x = x.contiguous()
        y = y.contiguous()
        nd = x.dim()
        B = x.shape[0]
        J = x.shape[1]

        x_sb, x_sj = x.stride(0), x.stride(1)
        y_sb, y_sj = y.stride(0), y.stride(1)

        if dim == 0:
            out = torch.empty((B, 1, J), device=x.device, dtype=x.dtype)
            o_sb, o_si, o_sj = 1, J, 1
        elif dim == 1:
            out = torch.empty((B, 1, J), device=x.device, dtype=x.dtype)
            o_sb, o_si, o_sj = J, J, 1
        else:
            out = torch.empty((B, J, 1), device=x.device, dtype=x.dtype)
            o_sb, o_si, o_sj = J, 1, 1

        BLK_B = 16
        BLK_J = 32
        grid = (triton.cdiv(B, BLK_B), triton.cdiv(J, BLK_J))
        _unsq_mul_kernel[grid](
            x, y, out, scaling_factor,
            B, J,
            x_sb, x_sj,
            y_sb, y_sj,
            o_sb, o_si, o_sj,
            BLK_B=BLK_B, BLK_J=BLK_J,
        )
        return out
