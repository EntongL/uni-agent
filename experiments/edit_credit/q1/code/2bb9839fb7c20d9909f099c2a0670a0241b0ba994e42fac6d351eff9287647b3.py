import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, C, D, BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr):
    # x shape: (A, B, C, D) = (64, 128, 512, 1024), contiguous
    # out shape: (A, 1, C, D) = (64, 1, 512, 1024)
    # Reduce max over dim=1 (B=128), then sigmoid
    #
    # x linear index: ((a * B + b) * C + c) * D + d
    # For fixed (a, c, d), varying b: stride = C * D
    # out linear index: (a * C + c) * D + d

    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)

    c_offsets = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    d_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    # Loop over a (dim 0)
    for a in range(0, 64):
        # Load tile: for each (c, d) in block, load B=128 values along dim 1
        # x index for (a, b, c, d) = ((a * 128 + b) * C + c) * D + d
        # = a * 128 * C * D + b * C * D + c * D + d
        base = a * 128 * C * D
        # For each b in 0..127, load a (BLOCK_C, BLOCK_D) tile
        # x_ptr + base + b * C * D + c_offsets[:, None] * D + d_offsets[None, :]
        max_val = tl.full([BLOCK_C, BLOCK_D], float('-inf'), dtype=tl.float32)
        for b in range(0, 128):
            tile = tl.load(x_ptr + base + b * C * D + c_offsets[:, None] * D + d_offsets[None, :])
            max_val = tl.maximum(max_val, tile)
        result = tl.sigmoid(max_val)
        # Store to out: out index = (a * C + c) * D + d
        tl.store(out_ptr + a * C * D + c_offsets[:, None] * D + d_offsets[None, :], result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        A, B, C, D = x.shape
        out = torch.empty((A, 1, C, D), dtype=x.dtype, device=x.device)
        BLOCK_C = 32
        BLOCK_D = 32
        grid = (C // BLOCK_C, D // BLOCK_D)
        _max_sigmoid_kernel[grid](x, out, C, D, BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return out
