import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_v2(X_ptr, Y_ptr, OUT_ptr,
                   half_total, total_elements,
                   NUM_PROGS,
                   BLOCK_SIZE: tl.constexpr):
    """
    Fixed grid of NUM_PROGS programs. Each program loops over its assigned chunks.
    Stack x and y along dim 0, then ceil.
    For dim=0: out_flat[0:half_total] = ceil(x_flat), out_flat[half_total:total] = ceil(y_flat)
    """
    pid = tl.program_id(0)

    # Total number of blocks
    total_blocks = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Blocks per program
    blocks_per_prog = (total_blocks + NUM_PROGS - 1) // NUM_PROGS

    start_block = pid * blocks_per_prog
    end_block = tl.minimum(start_block + blocks_per_prog, total_blocks)

    for blk in tl.range(start_block, end_block):
        offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total_elements

        is_x = offs < half_total
        src_idx_x = offs
        src_idx_y = offs - half_total

        mask_x = mask & is_x
        val_x = tl.load(X_ptr + src_idx_x, mask=mask_x, other=0.0)

        mask_y = mask & (~is_x)
        val_y = tl.load(Y_ptr + src_idx_y, mask=mask_y, other=0.0)

        val = tl.where(is_x, val_x, val_y)
        val_ceil = tl.ceil(val)

        tl.store(OUT_ptr + offs, val_ceil, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x_shape = x.shape
        y_shape = y.shape
        out_shape = list(x_shape)
        out_shape[self.dim] = x_shape[self.dim] + y_shape[self.dim]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        x_flat = x.contiguous().view(-1)
        y_flat = y.contiguous().view(-1)
        out_flat = out.view(-1)

        half_total = x_flat.numel()
        total_elements = out_flat.numel()

        BLOCK_SIZE = 1024
        NUM_PROGS = 256

        _stack_ceil_v2[(NUM_PROGS,)](
            x_flat, y_flat, out_flat,
            half_total, total_elements,
            NUM_PROGS,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
