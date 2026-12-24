import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, M, OUT,
                         B, R,
                         TILE: tl.constexpr):
    # Each program reduces one flattened row (length R) to a single mean,
    # then adds the learned scalar bias.
    pid = tl.program_id(0)
    row_base = X + pid * R
    s = tl.zeros((), dtype=tl.float32)
    for start in range(0, R, TILE):
        offs = start + tl.arange(0, TILE)
        m = offs < R
        v = tl.load(row_base + offs, mask=m, other=0.0)
        s += tl.sum(v)

    mean = s / R
    mval = tl.load(M)
    tl.store(OUT + pid, (mean + mval).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = self.flatten(x)
        B, R = x.shape
        out = torch.empty((B,), dtype=x.dtype, device=x.device)

        _flatten_mean_kernel[(B,)](
            x, self.mean, out,
            B, R,
            TILE=1024,
        )
        return out
