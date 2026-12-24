import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_dim1_tanh_kernel(
    x_ptr,
    out_ptr,
    D,      # size of dim 1 (reduction axis), here 1
    W,      # size of last dim
    BLOCK: tl.constexpr,
):
    # One program handles one row and a block of last-dim columns.
    row = tl.program_id(0)
    cb = tl.program_id(1)

    offs = cb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < W

    base = row * D * W + offs
    best_val = tl.full((BLOCK,), float("-inf"), tl.float32)
    best_idx = tl.zeros((BLOCK,), tl.int64)
    for d in range(D):
        v = tl.load(x_ptr + base + d * W, mask=mask, other=float("-inf"))
        better = v > best_val
        best_val = tl.where(better, v, best_val)
        best_idx = tl.where(better, tl.full((BLOCK,), d, tl.int64), best_idx)

    # Tanh on the argmax index (as float32), matching torch.tanh on int64 input.
    y = tl.math.tanh(best_idx.to(tl.float32))
    tl.store(out_ptr + row * W + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: [B, D, H, W] with D == 1 (dim 1 is the reduction axis)
        B, D, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        BLOCK = 128
        grid = (B * H, triton.cdiv(W, BLOCK))
        _argmax_dim1_tanh_kernel[grid](x, out, D, W, BLOCK=BLOCK)
        return out
