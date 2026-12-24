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
        e = base + tl.arange(0, BLOCK)
        emask = e < n
        w = e % width
        hw = e // width
        h = hw % height
        b = hw // height
        row_off = (b * height + h) * width + w
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for ch in tl.static_range(3):
            v = tl.load(x_ptr + (ch * height * width) + row_off, mask=emask, other=0.0).to(tl.float32)
            acc += v
        mean = acc / 3.0
        count = tl.zeros([BLOCK], dtype=tl.int32)
        for k in tl.static_range(NUM_B):
            bnd = tl.load(boundaries_ptr + k)
            count += (mean > bnd).to(tl.int32)
        tl.store(out_ptr + e, count.to(tl.int64), mask=emask)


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
        out = torch.zeros(n, dtype=torch.int64, device=x.device)
        BLOCK = 128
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
