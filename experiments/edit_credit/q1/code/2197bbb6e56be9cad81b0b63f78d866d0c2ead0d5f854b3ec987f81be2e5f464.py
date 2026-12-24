import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    X, OUT,
    ROWS, C,
    S0, S1, S2, S3,
    NUM_PROGS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed grid of NUM_PROGS programs; each loops over its assigned rows.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    row = tl.program_id(0)
    while row < ROWS:
        base = row * S0 + c_row_stride_helper(S1)  # placeholder never used
        tl.store(OUT + base, 0.0, mask=mask)
        row += NUM_PROGS


def _unused():
    pass


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError
