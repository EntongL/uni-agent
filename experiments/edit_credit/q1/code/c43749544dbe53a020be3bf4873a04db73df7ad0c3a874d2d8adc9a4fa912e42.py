import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    B,
    N,
    OUT,
    BLOCK_SIZE: tl.constexpr,
):
    # The reference flattens the whole input into a 1-D vector of N elements
    # and then averages it (mean over the flattened dim) to a single scalar,
    # which is broadcast to the (OUT,) output and has the `mean` parameter
    # added. We compute that one scalar with a fixed grid of 256 programs
    # looping tiles via tl.num_programs(0), then broadcast it.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    acc = tl.zeros([BLOCK_SIZE], dtype=x_ptr.dtype.element_ty)
    for start in range(pid * BLOCK_SIZE, N, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        acc += tl.load(x_ptr + offs, mask=mask)

    mean_val = tl.sum(acc, axis=0) / N
    mean_scalar = tl.load(mean_ptr)
    result = mean_val + mean_scalar

    o = tl.arange(0, BLOCK_SIZE)
    omask = o < OUT
    tl.store(out_ptr + o, tl.full([BLOCK_SIZE], result, dtype=x_ptr.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        N = C * H * W * B
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (256,)
        _flatten_mean_kernel[grid](
            x,
            self.mean,
            out,
            B,
            N,
            B,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
