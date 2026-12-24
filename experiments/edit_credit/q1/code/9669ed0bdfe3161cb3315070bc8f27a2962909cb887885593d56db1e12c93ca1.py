import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    boundaries_ptr,
    out_ptr,
    B,
    C,
    HW,
    NB,
    BLOCK: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # Reference: x = mean(x, dim=1); bucketize(x, boundaries).
    # x has shape [B, C, H, W]; mean over dim=1 (C) -> [B, H, W] = [B, HW].
    pid = tl.program_id(0)
    total = B * HW
    for start in range(pid, total, tl.num_programs(0)):
        idx = start + tl.arange(0, BLOCK)
        mask_i = idx < total
        b = idx // HW
        hw = idx % HW

        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for c in range(C):
            v = tl.load(x_ptr + (b * C + c) * HW + hw, mask=mask_i, other=0.0)
            acc += v
        mean = acc / C

        # bucketize (right=False): number of boundaries strictly less than mean.
        bidx = tl.arange(0, BLOCK_B)
        mask_v = bidx < NB
        bounds = tl.load(boundaries_ptr + bidx, mask=mask_v, other=float("inf"))
        cmp = (bounds[None, :] < mean[:, None]) & mask_v[None, :]
        bucket = tl.sum(cmp.to(tl.int32), axis=1).to(tl.float32)
        tl.store(out_ptr + idx, bucket, mask=mask_i)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        total = B * HW
        NB = self.boundaries.numel()
        out = torch.empty((B, H, W), dtype=torch.float32, device=x.device)
        BLOCK = 128
        BLOCK_B = 16
        while BLOCK_B < NB:
            BLOCK_B *= 2
        grid = (256,)
        _mean_bucketize_kernel[grid](
            x,
            self.boundaries,
            out,
            B,
            C,
            HW,
            NB,
            BLOCK=BLOCK,
            BLOCK_B=BLOCK_B,
        )
        return out
