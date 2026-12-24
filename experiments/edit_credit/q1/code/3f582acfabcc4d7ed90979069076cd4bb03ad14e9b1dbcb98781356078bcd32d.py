import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.fma(x, x, -0.5)          # z = x^2 - 0.5  (cos(gelu(z)))
    # exp(-z^2 / 2) via the standard exp2 form (avoids an expf ULP):
    #   exp(-z^2/2) = exp2(-z^2/2 * log2(e)) = exp2(-0.7213475204444817 * z^2)
    e = tl.exp2(-0.7213475204444817 * tl.fma(z, z, 0.0))
    c = tl.exp(x)                  # e^x
    t = tl.exp(x) + tl.exp(-x)     # 2*cosh(x)
    out = 0.5 * (t - e)            # cos(gelu(x)) = (2*cosh(x) - e^x)/2
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.float()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        grid = (triton.cdiv(n, 512),)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=512)
        return out
