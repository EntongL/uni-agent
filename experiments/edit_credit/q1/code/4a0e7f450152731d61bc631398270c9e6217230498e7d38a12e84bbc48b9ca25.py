import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Y, Mean, C, HW, N,
                         BLOCK: tl.constexpr):
    # one program per batch element b (program index b in [0, B))
    pid = tl.program_id(0)
    base = pid * C * HW
    total = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        total += tl.sum(tl.load(X + base + offs, mask=mask, other=0.0))
    res = total / N + tl.load(Mean)
    tl.store(Y + pid, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        if self.mean_dim == 1 and x.dim() == 4:
            B, C, H, W = x.shape
            N = C * H * W
            y = torch.empty((B,), device=x.device, dtype=x.dtype)
            _flatten_mean_kernel[(B,)](x, y, self.mean, C, H * W, N, BLOCK=1024)
            return y
        # Fallback: flatten and reduce along the reference's mean_dim.
        xf = x.flatten()
        if xf.dim() == 1:
            return torch.mean(xf) + self.mean
        out = torch.mean(xf, dim=self.mean_dim)
        return out + self.mean
