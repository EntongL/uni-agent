import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    # Grid: (num_i_blocks * num_j_blocks, num_b)
    # Each program handles one (b, i_block, j_block) tile
    # x shape: (64, 128, 512, 1024)
    # out shape: (64, 1, 512, 1024)

    pid = tl.program_id(0)
    b = tl.program_id(1)

    num_j_blocks = 1024 // BLOCK_J
    i_block = pid // num_j_blocks
    j_block = pid % num_j_blocks

    i_offs = i_block * BLOCK_I + tl.arange(0, BLOCK_I)
    j_offs = j_block * BLOCK_J + tl.arange(0, BLOCK_J)

    # For each (i, j) in this tile, compute max over k in [0, 128)
    # x[b, k, i, j] is at: b * 128 * 512 * 1024 + k * 512 * 1024 + i * 1024 + j
    # = b * 8388608 + k * 524288 + i * 1024 + j

    base_b = b * 128 * 512 * 1024

    result = tl.full([BLOCK_I, BLOCK_J], float('-inf'), dtype=tl.float32)

    for k in range(0, 128):
        # Load x[b, k, i_offs, j_offs]
        # offset: base_b + k * 524288 + i * 1024 + j
        offsets = base_b + k * 524288 + i_offs[:, None] * 1024 + j_offs[None, :]
        vals = tl.load(x_ptr + offsets)
        result = tl.maximum(result, vals)

    # Sigmoid and store
    y = tl.sigmoid(result)
    # out[b, 0, i, j] is at: b * 512 * 1024 + i * 1024 + j
    out_offsets = b * 512 * 1024 + i_offs[:, None] * 1024 + j_offs[None, :]
    tl.store(out_ptr + out_offsets, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        BLOCK_I = 32
        BLOCK_J = 32
        num_i_blocks = 512 // BLOCK_I
        num_j_blocks = 1024 // BLOCK_J
        grid = (num_i_blocks * num_j_blocks, shape[0])
        _max_sigmoid_kernel[grid](x, out, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
