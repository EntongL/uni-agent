import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    b_ptr,
    out_ptr,
    HW,
    C,
    CP: tl.constexpr,
    HW_BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    # One program per batch row. Each row has C channels of HW elements.
    pid = tl.program_id(0)
    base = pid * (C * HW)

    # Accumulate sum over channels for the whole HW vector.
    acc = tl.zeros([HW_BLOCK], dtype=tl.float32)
    for i in range(0, CP):
        if i < C:
            row = tl.load(x_ptr + base + i * HW + tl.arange(0, HW_BLOCK))
            acc += row.to(tl.float32)
    mean = acc / C

    # torch.bucketize: count of boundaries strictly less than the value.
    bidx = tl.arange(0, NB)
    bounds = tl.load(b_ptr + bidx)
    count = tl.sum((bounds < mean).to(tl.int32))

    tl.store(out_ptr + pid * HW + tl.arange(0, HW_BLOCK), count)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        HW = H * W
        out = torch.empty((batch, H, W), dtype=torch.int64, device=x.device)
        b = self.boundaries.to(device=x.device, dtype=torch.float32)
        cp = 1
        while cp < C:
            cp *= 2
        grid = (batch,)
        _mean_bucketize_kernel[grid](
            x,
            b,
            out,
            HW,
            C,
            CP=cp,
            HW_BLOCK=HW,
            NB=b.numel(),
            num_warps=4,
        )
        return out
