import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, y_ptr, N, out_ptr, BLOCK: tl.constexpr):
    # x, y layout: [2, N]  (N = B * split_size per split chunk)
    # y is the independent uniform-random target produced by torch.rand_like(x).
    # Each program reduces one split chunk, returning the per-element mean of the
    # smooth_l1 loss over that chunk (matching F.smooth_l1_loss default reduction).
    pid = tl.program_id(0)
    xb = x_ptr + pid * N
    yb = y_ptr + pid * N
    offs = tl.arange(0, BLOCK)
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        xv = tl.load(xb + idx, mask=mask, other=0.0).to(tl.float32)
        yv = tl.load(yb + idx, mask=mask, other=0.0).to(tl.float32)
        d = tl.abs(xv - yv)
        loss = tl.where(d < 1.0, 0.5 * d * d, d - 0.5)
        total += tl.sum(loss, axis=0)
    tl.store(out_ptr + pid, total / N)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        B, S = x.shape
        ns = self.split_size
        nsplit = S // ns
        x2 = x.reshape(nsplit, -1).contiguous()  # [nsplit, B*ns]
        N = x2.shape[1]
        y2 = torch.rand_like(x2)
        out = torch.empty(nsplit, dtype=x.dtype, device=x.device)
        _smooth_l1_kernel[(nsplit,)](x2, y2, N, out, BLOCK=128)
        return out
