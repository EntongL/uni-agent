import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    C,
    S,
    total,
    num_bounds,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # Each position handles one (row, spatial) slot, reducing over C channels.
    for pos in range(pid, total, nprog):
        row = pos // S
        s = pos % S
        offs = tl.arange(0, BLOCK)
        mask = offs < C
        vals = tl.load(x_ptr + row * C * S + offs * S + s, mask=mask, other=0.0)
        acc = tl.sum(vals.to(tl.float32), axis=0)
        m = acc / C
        bidx = tl.arange(0, BLOCK)
        bmask = bidx < num_bounds
        bounds = tl.load(boundaries_ptr + bidx, mask=bmask, other=float('inf'))
        count = tl.sum((m > bounds).to(tl.int32), axis=0)
        tl.store(out_ptr + pos, count)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        S = H * W
        total = N * S
        num_bounds = self.boundaries.shape[0]
        out = torch.empty(total, dtype=torch.int64, device=x.device)
        grid = (256,)
        _mean_bucketize_kernel[grid](
            x,
            out,
            self.boundaries,
            C,
            S,
            total,
            num_bounds,
            BLOCK=32,
        )
        return out.view(N, H, W)
