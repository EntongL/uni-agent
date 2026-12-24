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

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for c in range(C):
        ptr = X + b * C * H * W + c * H * W + h_off[:, None] * W + w_off[None, :]
        val = tl.load(ptr)
        val = tl.where(tl.isnan(val), 0.0, val)
        acc += val

    acc = tl.where(tl.isnan(acc), 0.0, acc)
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
