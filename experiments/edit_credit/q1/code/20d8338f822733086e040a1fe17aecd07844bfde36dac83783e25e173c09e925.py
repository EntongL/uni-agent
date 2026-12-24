import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    batch,
    height,
    width,
    n,
    BLOCK_E: tl.constexpr,
    NUM_B: tl.constexpr,
):
    C: tl.constexpr = 4
    num_prog = tl.num_programs(0)
    for base in range(tl.program_id(0) * BLOCK_E, n, num_prog * BLOCK_E):
        e = base + tl.arange(0, BLOCK_E)
        emask = e < n
        w = e % width
        hw = e // width
        h = hw % height
        b = hw // height
        c = tl.arange(0, C)
        # ptr shape [BLOCK_E, C]
        ptr = x_ptr + ((b * 3 + c[None, :]) * height + h[:, None]) * width + w[:, None]
        mask2 = emask[:, None] & (c[None, :] < 3)
        x = tl.load(ptr, mask=mask2, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=1) / 3.0
        count = tl.zeros([BLOCK_E], dtype=tl.int32)
        for k in tl.static_range(NUM_B):
            bnd = tl.load(boundaries_ptr + k)
            count += (mean > bnd).to(tl.int32)
        tl.store(out_ptr + e, count, mask=emask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        n = batch * height * width
        out = torch.empty(n, dtype=torch.int64, device=x.device)
        BLOCK_E = 64
        _mean_bucketize_kernel[(256,)](
            x,
            out,
            self.boundaries,
            batch,
            height,
            width,
            n,
            BLOCK_E=BLOCK_E,
            NUM_B=self.boundaries.numel(),
        )
        return out
