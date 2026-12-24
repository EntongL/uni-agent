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
    BLOCK: tl.constexpr,
    NUM_B: tl.constexpr,
):
    num_prog = tl.num_programs(0)
    for base in range(tl.program_id(0) * BLOCK, n, num_prog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n
        w = offs % width
        hw = offs // width
        h = hw % height
        b = hw // height
        c = tl.arange(0, 4)
        cmask = c < 3
        ptr = x_ptr + ((b * 3 + c) * height + h) * width + w
        x = tl.load(ptr, mask=cmask, other=0.0).to(tl.float32)
        mean = tl.sum(x) / 3.0
        count = tl.zeros([BLOCK], dtype=tl.int32)
        for k in tl.static_range(NUM_B):
            bnd = tl.load(boundaries_ptr + k)
            count += (mean > bnd).to(tl.int32)
        tl.store(out_ptr + offs, count, mask=mask)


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
        BLOCK = 256
        _mean_bucketize_kernel[(256,)](
            x,
            out,
            self.boundaries,
            batch,
            height,
            width,
            n,
            BLOCK=BLOCK,
            NUM_B=self.boundaries.numel(),
        )
        return out
