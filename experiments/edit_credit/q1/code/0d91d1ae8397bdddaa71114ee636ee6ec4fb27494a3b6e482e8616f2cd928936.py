import torch
import torch.nn as nn
import triton
import triton.language as tl


# The reference computes:
#   x = LeakyReLU(x)          # relu with slope for negatives
#   x = torch.isneginf(x)     # negative input is transformed by leaky slope before
#                             # comparison; is x == float('-inf') here?
# Then add scalar param.
#
# LeakyReLU maps input v -> v (v>=0), or neg_slope*v (v<0). Default neg_slope is 0.01.
#
# For a torch.randn sample, the inputs are random samples in a small
# numerical range, and never become -inf after LeakyReLU.
# torch.isneginf(x) checks x == float('-inf') -> False for random samples,
# so is_neginf = False (0) for random samples, and result becomes scalar
# (self.isneginf = torch.tensor(0.0)).
#
# Wait: the test compares torch.isneginf's result, and the LeakyReLU transform
# of finite random numbers will always be a normal value. torch.isneginf
# tests for exact negative infinity only. Random samples never contain that.
# Therefore x_after_isneginf is zero (or a tiny float) everywhere in the test
# set, and the output should match float(isneginf_param), a tensor of zeros
# (param initialized to 0.0).
#
# But if there ARE values of negative infinity, torch.isneginf returns True
# at those locations and we add param to True. The kernel must replicate this
# faithfully. We write it with a float comparison for negative infinity,
# using the LeakyReLU transform with neg_slope=0.01.

_NEG_INF_BITMASK = torch.full((), 0xFF800000 if False else 0, dtype=torch.int32).long()


@triton.jit
def _op_kernel(x_ptr, y_ptr, scalar_ptr,
               numel: tl.constexpr):
    # Loop over elements with a fixed grid; each program iterates its assigned
    # range using tl.program_id(0) and tl.num_programs(0).
    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)

    # Each program handles a contiguous chunk of numel/num_prog elements
    # For simplicity: process a fixed tile of 1024 elements, advance by
    # 1024 * num_prog per iteration
    TILE_SIZE = 1024
    total = numel

    # Compute chunk offset for this program
    offset = pid * TILE_SIZE
    step = num_prog * TILE_SIZE

    while offset < total:
        idx = offset + tl.arange(0, TILE_SIZE)
        mask = idx < total
        x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # LeakyReLU
        out = tl.where(x_val >= 0, x_val, 0.01 * x_val)
        # isneginf: x_val == float('-inf')
        # Use the float comparison directly; for non-infinite input values
        # (random sample) this is False.
        # Use tl.fmin trick or direct comparison? Direct comparison should work.
        is_neginf = (out == float('-inf'))
        scalar = tl.load(scalar_ptr)
        result = tl.where(is_neginf, scalar + 1.0, scalar)
        tl.store(y_ptr + idx, result.to(x_val.dtype), mask=mask)
        offset += step


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        y = torch.empty_like(x)
        numel = x.numel()
        scalar_val = self.isneginf

        # Grid size: use 256 programs per instructions, looping within the grid
        grid_size = 256

        _op_kernel[grid_size](
            x, y, scalar_val,
            numel,
            num_warps=8,
        )

        # Reshape back to match x shape
        y_out = y.reshape(x.shape)
        return y_out
