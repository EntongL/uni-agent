import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    boundaries_ptr,
    out_ptr,
    C,
    HW,
    NB,
    BLOCK_HW: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # Each program computes the mean over dim=1 (C*HW elements) for one batch
    # element, then bucketizes against the sorted boundaries.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for b in range(pid, C, npg):
        # mean over dim=1: C channels * HW spatial elements
        acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        base = x_ptr + b * C * HW
        for off in range(0, C * HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < C * HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            acc += v
        mean = tl.sum(acc) / (C * HW)

        # bucketize: index of first boundary >= mean (torch.bucketize default)
        bidx = tl.arange(0, BLOCK_B)
        bmask = bidx < NB
        bounds = tl.load(boundaries_ptr + bidx, mask=bmask, other=float("inf"))
        bucket = tl.sum((mean < bounds).to(tl.int32), axis=0)
        tl.store(out_ptr + b, bucket)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        NB = self.boundaries.numel()
        out = torch.empty((B,), dtype=torch.int64, device=x.device)
        if B == 0:
            return out
        BLOCK_HW = 1024
        BLOCK_B = 16
        while BLOCK_B < NB:
            BLOCK_B *= 2
        grid = (256,)
        _mean_bucketize_kernel[grid](
            x,
            self.boundaries,
            out,
            C,
            HW,
            NB,
            BLOCK_HW=BLOCK_HW,
            BLOCK_B=BLOCK_B,
        )
        return out
