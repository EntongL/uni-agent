import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_bucketize_kernel(
    x_ptr,
    out_ptr,
    boundaries_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    N,
    NUM_BOUNDARIES: tl.constexpr,
):
    # Each program handles one batch element: compute mean over (C, H, W)
    # then bucketize against boundaries.
    n = tl.program_id(0)
    if n >= N:
        return

    # x shape: (N, C, HW) flattened over C*HW
    base = x_ptr + n * (C * HW)
    acc = tl.zeros([C * HW], dtype=tl.float32)
    for start in range(0, C * HW, 256):
        offs = start + tl.arange(0, 256)
        mask = offs < C * HW
        vals = tl.load(base + offs, mask=mask, other=0.0)
        acc += vals.to(tl.float32)
    mean = tl.sum(acc) / (C * HW)

    # bucketize: count boundaries b such that b <= mean (right=False)
    bidx = tl.arange(0, NUM_BOUNDARIES)
    bvals = tl.load(boundaries_ptr + bidx)
    cnt = tl.sum((bvals <= mean).to(tl.int32))
    tl.store(out_ptr + n, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )
        self._num_boundaries = len(boundaries)

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        C = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        out = torch.empty(N, dtype=torch.int64, device=x.device)
        grid = (N,)
        _mean_bucketize_kernel[grid](
            x,
            out,
            self.boundaries,
            C=C,
            HW=HW,
            N=N,
            NUM_BOUNDARIES=self._num_boundaries,
        )
        return out
