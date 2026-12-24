import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softmax_gather_kernel(x, indices, out,
                          B, C, D,
                          BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    d_block_start = tl.program_id(1) * BLOCK_D
    d_offsets = d_block_start + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < D

    # c axis is small (num_classes), handle fully
    c_offsets = tl.arange(0, C_POW2)
    c_mask = c_offsets < C

    # Load x[b, c, d] for all c and block of d: shape (C_POW2, BLOCK_D)
    # x strides: row-major (B, C, D)
    xp = x + (b * C + c_offsets[:, None]) * D + d_offsets[None, :]
    mask2 = c_mask[:, None] & d_mask[None, :]
    x_tile = tl.load(xp, mask=mask2, other=float('-inf'))

    # softmax over c axis (axis 0)
    x_max = tl.max(x_tile, 0)  # shape (BLOCK_D,)
    exp_x = tl.exp(x_tile - x_max[None, :])
    sum_exp = tl.sum(exp_x, 0)  # shape (BLOCK_D,)
    softmax_vals = exp_x / sum_exp[None, :]  # (C_POW2, BLOCK_D)

    # Load indices[b, 0, d]: shape (BLOCK_D,)
    idx = tl.load(indices + b * D + d_offsets, mask=d_mask, other=0)  # (BLOCK_D,)

    # gather: for each d, pick softmax_vals[idx[d], d]
    # Use sum over masked gather element
    # Build selection mask (C_POW2, BLOCK_D)
    gather_mask = (c_offsets[:, None] == idx[None, :]) & d_mask[None, :]
    result = tl.sum(tl.where(gather_mask, softmax_vals, 0.), 0)  # (BLOCK_D,)

    out_ptr = out + b * D + d_offsets
    tl.store(out_ptr, result, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        out = torch.empty((B, 1, D), device=x.device, dtype=x.dtype)
        # next pow2 of C for axis vectorisation
        C_POW2 = triton.next_power_of_2(C)
        BLOCK_D = 32
        grid = (B, triton.cdiv(D, BLOCK_D))
        softmax_gather_kernel[grid](x, indices, out, B, C, D,
                                    BLOCK_D=BLOCK_D, C_POW2=C_POW2)
        return out
