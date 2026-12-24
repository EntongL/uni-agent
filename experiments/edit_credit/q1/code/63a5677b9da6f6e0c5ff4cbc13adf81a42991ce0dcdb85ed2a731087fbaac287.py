import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_roll_kernel(X, OUT,
                      B, C, H, W,
                      SHIFT_H, SHIFT_W,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    b = pid_bh // C
    c = pid_bh % C

    # width tile start
    w0 = pid_w * BLOCK_W

    offs_h_in_base = tl.arange(0, BLOCK_H)
    offs_w_in_base = tl.arange(0, BLOCK_W)

    # We iterate over output height rows in tiles of BLOCK_H.
    # For each output row h_out, source row h_in = (h_out - SHIFT_H) % H
    # For each output col w_out, source col w_in = (w_out - SHIFT_W) % W

    base_out = X  # same layout
    # pointer to X[b, c, 0, 0]
    x_bc = X + (b * C + c) * H * W

    for h_tile in tl.range(0, H, BLOCK_H):
        h_out = h_tile + offs_h_in_base
        h_in = (h_out - SHIFT_H) % H
        # output cols
        w_out = w0 + offs_w_in_base
        w_in = (w_out - SHIFT_W) % W

        # source pointer: x_bc + h_in[:,None]*W + w_in[None,:]
        src_ptrs = x_bc + h_in[:, None] * W + w_in[None, :]
        vals = tl.load(src_ptrs)
        vals = tl.ceil(vals)

        dst_ptrs = OUT + (b * C + c) * H * W + h_out[:, None] * W + w_out[None, :]
        tl.store(dst_ptrs, vals)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        SHIFT_H = 1
        SHIFT_W = 2
        BLOCK_H = 16
        BLOCK_W = 32
        grid = (B * C, triton.cdiv(W, BLOCK_W))
        _ceil_roll_kernel[grid](x, out, B, C, H, W, SHIFT_H, SHIFT_W,
                                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
