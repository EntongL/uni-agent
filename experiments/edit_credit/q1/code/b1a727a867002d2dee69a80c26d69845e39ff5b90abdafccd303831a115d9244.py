import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_small(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # One program handles one BLOCK_SIZE tile of the flattened tensor.
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    r = tl.maximum(x, 0.0)                    # torch.relu(x)
    res = tl.where(r > 0.5, r, r * 2.0)       # torch.where(r > 0.5, r, r * 2)
    tl.store(out_ptr + offsets, res, mask=mask)


@triton.jit
def _relu_where_large(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of programs; each loops tiles with a stride of total progs.
    start_pid = tl.num_programs(0)
    pid0 = tl.program_id(0)
    block_ptr_offset = pid0 * BLOCK_SIZE
    step = start_pid * BLOCK_SIZE
    for block_start in tl.range(block_ptr_offset, n_elements, step):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        r = tl.maximum(x, 0.0)                # torch.relu(x)
        res = tl.where(r > 0.5, r, r * 2.0)   # torch.where(r > 0.5, r, r * 2)
        tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 1024
        # Reference tensor is small; grid = cdiv(n, BLOCK) stays far under the
        # 65535-program cap. Fall back to the strided-loop kernel only if a
        # per-tile grid would exceed the cap (huge tensors), using a fixed grid.
        per_tile_grid = triton.cdiv(n_elements, BLOCK_SIZE)
        if per_tile_grid <= 32768:
            _relu_where_small[(per_tile_grid,)](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        else:
            fixed_grid = 256
            _relu_where_large[(fixed_grid,)](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
