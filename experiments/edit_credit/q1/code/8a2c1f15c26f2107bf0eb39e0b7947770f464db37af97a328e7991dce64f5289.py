import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Y, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(X + offs, mask=m, other=0.0)
    e = tl.erf(a)
    gelu = a * 0.5 * (1.0 + e)
    tl.store(Y + offs, gelu, mask=m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        # DIAGNOSTIC ONLY (temporary candidate to probe tl.erf on this backend).
        vals = torch.tensor([1.0, 0.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5, 3.0,
                             -3.0, 0.25, -0.25, 1.25, -1.25, 2.5, -2.5, 0.75, -0.75, 1.75,
                             -1.75, 2.25, -2.25, 0.1, -0.1, 0.9, -0.9, 1.9, -1.9, 3.5, -3.5, 4.0],
                            dtype=torch.float32, device=x.device)
        y = torch.empty(32, dtype=torch.float32, device=x.device)
        _diag_kernel[(1,)](vals, y, 32, BLOCK=32)
        return y
