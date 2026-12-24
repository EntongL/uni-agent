import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(
    x_ptr,
    mean_ptr,
    B,
    C,
    HW,
    BLOCK: tl.constexpr,
):
    # Compute mean over dim=1 (C channels) for each (b, hw) output element.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = B * HW

    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // HW
        hw = offs % HW

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for c in range(C):
            v = tl.load(x_ptr + (b * C + c) * HW + hw, mask=mask, other=0.0).to(tl.float32)
            acc += v
        tl.store(mean_ptr + offs, acc / C, mask=mask)


@triton.jit
def _bucketize_kernel(
    mean_ptr,
    boundaries_ptr,
    out_ptr,
    total,
    NB,
    BLOCK: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # Elementwise bucketize (right=False): index of first boundary >= mean,
    # i.e. the number of boundaries strictly less than mean.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        m = tl.load(mean_ptr + offs, mask=mask, other=0.0)

        bidx = tl.arange(0, BLOCK_B)
        bmask = bidx < NB
        bounds = tl.load(boundaries_ptr + bidx, mask=bmask, other=float("inf"))
        cmp = (bounds[None, :] < m[:, None]) & bmask[None, :]
        bucket = tl.sum(cmp.to(tl.int32), axis=1)
        tl.store(out_ptr + offs, bucket, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        total = B * HW
        NB = self.boundaries.numel()
        mean = torch.empty((B, H, W), dtype=torch.float32, device=x.device)
        out = torch.empty((B, H, W), dtype=torch.int64, device=x.device)
        if total == 0:
            return out
        BLOCK = 128
        BLOCK_B = 16
        while BLOCK_B < NB:
            BLOCK_B *= 2
        grid = (256,)
        _mean_kernel[grid](x, mean, B, C, HW, BLOCK=BLOCK)
        _bucketize_kernel[grid](mean, self.boundaries, out, total, NB, BLOCK=BLOCK, BLOCK_B=BLOCK_B)
        return out
