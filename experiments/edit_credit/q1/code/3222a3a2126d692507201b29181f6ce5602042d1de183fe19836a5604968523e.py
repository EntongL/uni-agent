import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, OUT, mean, C, H, W, BLOCK: tl.constexpr):
    # X: (N, C, H, W) contiguous, mean_dim == 1 -> reduce over C.
    # OUT: (N, H, W)
    hw = tl.program_id(0)
    c_off = tl.arange(0, BLOCK)
    mask = c_off < C
    vals = tl.load(X + c_off * (H * W) + hw, mask=mask, other=0.0)
    m = tl.sum(vals) / C
    tl.store(OUT + hw, m + tl.load(mean))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty((h * w,), device=x.device, dtype=x.dtype)
        grid = (h * w,)
        _flatten_mean_kernel[grid](x, out, self.mean, c, h, w, BLOCK=8)
        return out
