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
    C,
    CP: tl.constexpr,
    NB: tl.constexpr,
):
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    for n in range(pid0, N, nprog):
        # Load the C channel values (padded to power-of-2 CP) for this position.
        cidx = tl.arange(0, CP)
        mask = cidx < C
        vals = tl.load(x_ptr + n * HW + cidx * HW, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(vals) / C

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
        cp = 1
        while cp < C:
            cp *= 2
        grid = (256,)
        _mean_bucketize_kernel[grid](
            x,
            b,
            out,
            HW,
            N,
            C,
            CP=cp,
            NB=b.numel(),
            num_warps=1,
        )
        return out
