import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    b_ptr,
    out_ptr,
    C,
    n_batch,
    HW: tl.constexpr,
    NB: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_batch:
        return

    # Sum over the C*HW elements of this batch row, then divide by C*HW.
    total = tl.zeros([1], dtype=tl.float32)
    for i in range(0, C * HW, HW):
        offs = i + tl.arange(0, HW)
        total += tl.sum(tl.load(x_ptr + pid * (C * HW) + offs).to(tl.float32))
    mean = total / (C * HW)

    # torch.bucketize: count of boundaries strictly less than the value.
    bidx = tl.arange(0, NB)
    bounds = tl.load(b_ptr + bidx)
    count = tl.sum((bounds < mean).to(tl.int32))

    tl.store(out_ptr + pid, count)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        out = torch.empty((batch,), dtype=torch.int64, device=x.device)
        b = self.boundaries.to(device=x.device, dtype=torch.float32)
        grid = (batch,)
        _mean_bucketize_kernel[grid](
            x,
            b,
            out,
            C,
            batch,
            HW=H * W,
            NB=b.numel(),
            num_warps=4,
        )
        return out
