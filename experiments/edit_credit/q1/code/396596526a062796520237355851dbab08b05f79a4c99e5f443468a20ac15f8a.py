import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_isneginf_kernel(x_ptr, isneginf_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    isneginf_val = tl.load(isneginf_ptr)
    tile_count = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    per_program = (tile_count + num_programs - 1) // num_programs
    start_tile = pid * per_program
    end_tile = tl.minimum(start_tile + per_program, tile_count)
    for t in range(start_tile, end_tile):
        offs = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        leaky = tl.where(x > 0, x, 0.01 * x)
        # Portable isneginf: v is -inf iff v < 0 and v is infinite.
        v = leaky * leaky
        isinf = (v == float("inf")) & (v != float("nan"))
        isneg = tl.where(isinf & (leaky < 0), 1.0, 0.0)
        res = isneg + isneginf_val
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (256,)
        _leaky_relu_isneginf_kernel[grid](x, self.isneginf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
