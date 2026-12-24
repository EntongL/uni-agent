import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_flat_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = tl.maximum(x, tl.zeros((), dtype=x.dtype))
    y = r * r
    tl.store(OUT + offsets, y, mask=mask)


@triton.jit
def _relu_square_loop_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # Fixed 256-program grid looping tiles via tl.num_programs(0).
    NUM_PROGS = tl.num_programs(0)
    pid = tl.program_id(0)
    total_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for b in tl.range(pid, total_blocks, NUM_PROGS):
        offsets = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X + offsets, mask=mask)
        r = tl.maximum(x, tl.zeros((), dtype=x.dtype))
        y = r * r
        tl.store(OUT + offsets, y, mask=mask)


_BLOCK_SIZE = 1024


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        total_blocks = (n_elements + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        if total_blocks <= 65535:
            _relu_square_flat_kernel[(total_blocks,)](x_in, out, n_elements, BLOCK_SIZE=_BLOCK_SIZE)
        else:
            _relu_square_loop_kernel[(256,)](x_in, out, n_elements, BLOCK_SIZE=_BLOCK_SIZE)
        return out.view(x.shape)
