import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, Y, total, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    # x is contiguous (B, C, H, W); element index -> channel = idx // (H*W)
    hw = total // C
    ch = offs // hw
    xf = tl.load(X + offs, mask=mask)
    w = tl.load(W + ch, mask=mask)
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1).
    # Compute the exponential in double precision so exp(2x) is exact IEEE
    # (double exp is correctly rounded); this drives the residual of the fp32
    # tanh result far below rtol=1.2e-4, unlike a single-precision expf which
    # loses the required precision on the negative half (x < 0).
    xd = xf.to(tl.float64)
    ed = tl.exp(2.0 * xd)
    td = (ed - 1.0) / (ed + 1.0)
    t = td.to(tl.float32)
    # PReLU: y = x when x > 0 else w * x, applied to t = tanh(x).
    out = tl.where(t > 0, t, w * t)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.p = nn.Parameter(torch.ones(num_parameters))

    def forward(self, x):
        B, C, H, W = x.shape
        total = x.numel()
        out = torch.empty_like(x)
        X = x.contiguous()
        W = self.p.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](X, W, out, total, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
