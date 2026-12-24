import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sigmoid_fused_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr, LOOP_MULT: tl.constexpr):
    """
    Compute y = sigmoid( silu(x) ) = sigmoid( x * sigmoid(x) ) elementwise.
    Each program handles a chunk of elements strided by program id; tiles within
    the program are stepped by BLOCK_SIZE. Uses fixed grid via tl.num_programs.
    """
    start_pid = tl.program_id(0)
    block_start = start_pid * BLOCK_SIZE
    # Number of sub-blocks this program owns to reach total.
    # total elements covered; stride across programs handled by block offset loop.
    for _ in tl.static_range(LOOP_MULT):
        block = block_start + _ * BLOCK_SIZE * tl.num_programs(0)
        offs = block + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        sx = tl.sigmoid(x)
        silu = x * sx
        y = tl.sigmoid(silu)
        tl.store(OUT + offs, y, mask=mask)


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total = x.numel()
        if total == 0:
            return out

        BLOCK_SIZE = 1024
        # fixed grid capped so that block loop stays bounded; pick programs so that
        # each program's chunk is whole tiles of BLOCK_SIZE.
        # We want total to be divisible cleanly: cover with ceil(total/BLOCK_SIZE) tiles
        # split across programs but keep a FIXED grid independent of input shape magnitude
        # per instruction (grid of up to 256 programs). Use grid = min(tiles, cap).
        tiles = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        CAP = 256
        grid = tiles if tiles < CAP else CAP
        # Each program strides by grid*BLOCK_SIZE; ensure loop reaches end.
        # Number of full strides per program = ceil(total / (grid*BLOCK_SIZE))
        LOOP_MULT = _next_pow2((total + (grid * BLOCK_SIZE) - 1) // (grid * BLOCK_SIZE))
        # Ensure enough iterations to cover remainder even with last partial tile.
        _silu_sigmoid_fused_kernel[(grid,)](x, out, total, BLOCK_SIZE=BLOCK_SIZE, LOOP_MULT=LOOP_MULT)
        return out
