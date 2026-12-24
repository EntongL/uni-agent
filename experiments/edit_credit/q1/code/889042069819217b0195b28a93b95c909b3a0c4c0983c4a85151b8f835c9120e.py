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
    N,
    C: tl.constexpr,
    NB: tl.constexpr,
):
    # Loop over output positions with a fixed grid of programs.
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    for n in range(pid0, N, nprog):
        # Reduce over the C channel axis (dim=1) for this (batch, h*w) position.
        total = tl.zeros([C], dtype=tl.float32)
        for i in range(0, C):
            total += tl.load(x_ptr + n * HW + i * HW + 0).to(tl.float32)
        mean = tl.sum(total) / C

        # torch.bucketize: count of boundaries strictly less than the value.
        bidx = tl.arange(0, NB)
        bounds = tl.load(b_ptr + bidx)
        count = tl.sum((bounds < mean).to(tl.int32))

        tl.store(out_ptr + n, count)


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
        N = batch * HW
        out = torch.empty((batch, H, W), dtype=torch.int64, device=x.device)
        b = self.boundaries.to(device=x.device, dtype=torch.float32)
        grid = (256,)
        _mean_bucketize_kernel[grid](
            x,
            b,
            out,
            HW,
            N,
            C=C,
            NB=b.numel(),
            num_warps=1,
        )
        return out
