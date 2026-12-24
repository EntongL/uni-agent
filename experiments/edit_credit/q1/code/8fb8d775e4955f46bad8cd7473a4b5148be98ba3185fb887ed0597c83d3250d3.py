import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, n2, n3, n4, total_work, TILE: tl.constexpr):
    # x shape: (n1, n2, n3, n4), contiguous. n1=64, n2=128, n3=512, n4=1024
    # out shape: (n1, 1, n3, n4)
    # Reduce max over axis 1 (n2), apply sigmoid.
    #
    # Work item: one (n1, n3, n4_tile) where n4_tile is a TILE-sized chunk of n4.
    # total_work = n1 * n3 * (n4 // TILE)
    # For each work item, reduce over n2.
    #
    # Fixed grid of 256 programs.
    num_pid = tl.num_programs(0)
    pid = tl.program_id(0)

    n4_tiles = n4 // TILE
    n3_n4_tiles = n3 * n4_tiles

    for work_idx in range(pid, total_work, num_pid):
        n1 = work_idx // n3_n4_tiles
        remainder = work_idx % n3_n4_tiles
        n3 = remainder // n4_tiles
        n4_tile = remainder % n4_tiles
        n4_start = n4_tile * TILE
        n4_offsets = n4_start + tl.arange(0, TILE)

        # x[n1, n2, n3, n4] offset = ((n1 * n2 + n2_idx) * n3 + n3) * n4 + n4
        base = (n1 * n2) * n3 * n4 + n3 * n4 + n4_start
        stride_n2 = n3 * n4

        result = tl.full([TILE], float('-inf'), dtype=tl.float32)
        for n2_idx in range(n2):
            offsets = base + n2_idx * stride_n2 + tl.arange(0, TILE)
            vals = tl.load(x_ptr + offsets)
            result = tl.maximum(result, vals)

        y = tl.sigmoid(result)
        # out[n1, 0, n3, n4] offset = (n1 * n3 + n3) * n4 + n4
        out_offsets = (n1 * n3 + n3) * n4 + n4_start + tl.arange(0, TILE)
        tl.store(out_ptr + out_offsets, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n1, n2, n3, n4 = x.shape
        out = torch.empty((n1, 1, n3, n4), device=x.device, dtype=x.dtype)
        TILE = 128
        n4_tiles = n4 // TILE
        total_work = n1 * n3 * n4_tiles
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, n2, n3, n4, total_work, TILE=TILE)
        return out
