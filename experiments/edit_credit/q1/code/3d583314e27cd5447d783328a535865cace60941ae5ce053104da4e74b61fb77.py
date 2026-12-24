import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_dim0_kernel(X, Y, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    """
    Stack x and y along dim 0 (prepend new axis), then ceil.
    Output shape: (2, *) where * is x.shape.
    Memory layout: OUT[0] = ceil(x) in first total_elems, OUT[1] = ceil(y) in next total_elems.
    Grid: (2 * cdiv(total_elems, BLOCK_SIZE),)
    First half of programs handle X, second half handle Y.
    """
    pid = tl.program_id(0)
    num_tiles = tl.cdiv(total_elems.to(tl.int32), BLOCK_SIZE)

    if pid < num_tiles:
        # First half: ceil(X) -> OUT[0, ...]
        off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = off < total_elems
        v = tl.load(X + off, mask=m)
        tl.store(OUT + off, tl.ceil(v), mask=m)
    else:
        # Second half: ceil(Y) -> OUT[1, ...]
        local_pid = pid - num_tiles
        off = local_pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = off < total_elems
        v = tl.load(Y + off, mask=m)
        tl.store(OUT + total_elems + off, tl.ceil(v), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        total_elems = x.numel()
        # Output shape: insert size-2 dim at self.dim
        out_shape = list(x.shape)
        out_shape.insert(self.dim, 2)
        OUT = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 1024
        num_tiles = triton.cdiv(total_elems, BLOCK_SIZE)
        grid = (2 * num_tiles,)
        _stack_ceil_dim0_kernel.grid(grid)(x, y, OUT, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return OUT
