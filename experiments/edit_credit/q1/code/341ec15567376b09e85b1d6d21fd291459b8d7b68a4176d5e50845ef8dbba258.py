import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool_kernel(x_ptr, out_ptr, N, C, H, W,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (n, c) plane's 2x2 maxpool over the full HxW.
    # H and W are even (256). Output is (H//2) x (W//2).
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * H * W
    # Loop over output rows in tiles of BLOCK_H, full width W in one go (W=256).
    for oh in range(0, H // 2, BLOCK_H):
        # input row indices: 2*oh + i, 2*oh + i + 1 for i in [0, BLOCK_H)
        row0 = 2 * (oh + tl.arange(0, BLOCK_H))
        row1 = row0 + 1
        col = tl.arange(0, BLOCK_W)
        # load 2x2 blocks
        a00 = tl.load(x_ptr + base + row0[:, None] * W + col[None, :])
        a01 = tl.load(x_ptr + base + row0[:, None] * W + (col[None, :] + 1))
        a10 = tl.load(x_ptr + base + row1[:, None] * W + col[None, :])
        a11 = tl.load(x_ptr + base + row1[:, None] * W + (col[None, :] + 1))
        # hardtanh: clamp to [-1, 1]
        a00 = tl.minimum(tl.maximum(a00, -1.0), 1.0)
        a01 = tl.minimum(tl.maximum(a01, -1.0), 1.0)
        a10 = tl.minimum(tl.maximum(a10, -1.0), 1.0)
        a11 = tl.minimum(tl.maximum(a11, -1.0), 1.0)
        m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))
        # store to output: shape (N, C, H//2, W//2)
        out_base = (n * C + c) * (H // 2) * (W // 2)
        tl.store(out_ptr + out_base + (oh + tl.arange(0, BLOCK_H))[:, None] * (W // 2)
                 + (tl.arange(0, BLOCK_W) // 2)[None, :], m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), device=x.device, dtype=x.dtype)
        BLOCK_H = 8
        BLOCK_W = W  # 256
        grid = (N, C)
        _hardtanh_maxpool_kernel[grid](x, out, N, C, H, W,
                                       BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
