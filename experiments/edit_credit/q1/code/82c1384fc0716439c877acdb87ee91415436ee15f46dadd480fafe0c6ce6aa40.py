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
    H,
    W,
    NB,
    num_rows,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    # Sum over the (C*H*W) elements of this row.
    n = C * H * W
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(x_ptr + row * n + offs, mask=mask, other=0.0)
        acc += vals
    mean = tl.sum(acc) / n
    # bucketize: count of boundaries <= mean
    bidx = tl.arange(0, BLOCK)
    bmask = bidx < NB
    bounds = tl.load(boundaries_ptr + bidx, mask=bmask, other=0.0)
    idx = tl.sum(tl.where(mean >= bounds, 1, 0))
    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self._boundaries = torch.tensor(boundaries, dtype=torch.float32)

    def forward(self, x):
        B, C, H, W = x.shape
        num_rows = B
        n = C * H * W
        out = torch.empty((B,), device=x.device, dtype=torch.int64)
        boundaries = self._boundaries.to(x.device)
        BLOCK = 256
        NB = boundaries.numel()
        _mean_bucketize_kernel[(num_rows,)](
            x,
            out,
            boundaries,
            C,
            H,
            W,
            NB,
            num_rows,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out.reshape((B, C, H, W))
