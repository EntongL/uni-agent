import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_dim1_nan2num_kernel(
    X, OUT,
    B, C, H, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = tl.program_id(2)

    h_off = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # Step 1: replicate torch.sum(x, dim=1, keepdim=True).
    # A non-finite input (NaN/Inf) makes the whole row-sum non-finite (NaN).
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for c in range(C):
        ptr = X + b * C * H * W + c * H * W + h_off[:, None] * W + w_off[None, :]
        acc += tl.load(ptr)

    # Step 2: replicate torch.nan_to_num(x) (defaults: nan->0.0, posinf->+0.0,
    # neginf->-0.0, finite unchanged).  A finite sum stays untouched; any
    # non-finite sum (NaN or +/-Inf) is replaced with 0.0.
    finite = (acc == acc) & (acc < 3.4028234663852886e38) & (acc > -3.4028234663852886e38)
    acc = tl.where(finite, acc, 0.0)

    out_ptr = OUT + b * H * W + h_off[:, None] * W + w_off[None, :]
    tl.store(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B)
        _sum_dim1_nan2num_kernel[grid](x, out, B, C, H, W, BLOCK_H, BLOCK_W)
        return out
