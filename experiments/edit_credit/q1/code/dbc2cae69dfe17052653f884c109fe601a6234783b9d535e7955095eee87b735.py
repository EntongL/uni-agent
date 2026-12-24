import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    C,
    HW,
    N,
    num_bounds,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # Sum over C*HW elements for this row, looping in BLOCK tiles.
    for start in range(0, C * HW, BLOCK):
        idx = start + offs
        mask = idx < C * HW
        vals = tl.load(x_ptr + row * C * HW + idx, mask=mask, other=0.0)
        acc += vals.to(tl.float32)
    mean = tl.sum(acc) / (C * HW)
    # broadcast mean into a scalar for comparison
    m = tl.sum(acc) / (C * HW)
    # count number of boundaries < mean
    bidx = tl.arange(0, BLOCK)
    bmask = bidx < num_bounds
    bounds = tl.load(boundaries_ptr + bidx, mask=bmask, other=float('inf'))
    count = tl.sum((m > bounds).to(tl.int32), axis=0)
    tl.store(out_ptr + row, count)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        N = x.shape[0]
        HW = H * W
        num_bounds = self.boundaries.shape[0]
        out = torch.empty(N, dtype=torch.int64, device=x.device)
        block = 1024
        grid = (N,)
        _mean_bucketize_kernel[grid](
            x,
            out,
            self.boundaries,
            C,
            HW,
            N,
            num_bounds,
            BLOCK=block,
        )
        return out
