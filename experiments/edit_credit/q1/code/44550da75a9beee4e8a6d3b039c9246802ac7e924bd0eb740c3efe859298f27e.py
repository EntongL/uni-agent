import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_isinf_flat_kernel(X, Y, n_elements, num_tiles, BLOCK_SIZE: tl.constexpr):
    # Grid-stride loop over flat tiles; squeeze only drops size-1 dims so the
    # C-order flat element order of squeezed(x) equals that of x.
    start_pid = tl.program_id(0)
    step_size = tl.num_programs(0)
    tile = start_pid
    while tile < num_tiles:
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        # isinf portable across backends: equality with +/- infinity.
        res = (x == float("inf")) | (x == float("-inf"))
        tl.store(Y + offs, res, mask=mask)
        tile += step_size


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.squeeze(x) drops every size-1 dim; record the resulting shape.
        sq_shape = tuple(d for d in x.shape if d != 1)
        n_elements = x.numel()

        y = torch.empty(sq_shape, dtype=torch.bool, device=x.device)

        if n_elements == 0:
            return y

        xf = x.reshape(-1)
        yf = y.reshape(-1)

        BLOCK_SIZE = 1024
        num_tiles = triton.cdiv(n_elements, BLOCK_SIZE)
        GRID = 256
        _squeeze_isinf_flat_kernel[(GRID,)](xf, yf, n_elements, num_tiles, BLOCK_SIZE=BLOCK_SIZE)
        return y
