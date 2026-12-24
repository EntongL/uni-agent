import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_silu_kernel(inp_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xr = tl.load(inp_ptr + offs, mask=mask)
    xd = xr.to(tl.float64)

    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2))), high-precision internal.
    inv_sqrt2 = 0.70710678118654752440
    et = tl.erf(xd * inv_sqrt2)
    gelu = 0.5 * xd * (1.0 + et)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    neg_ex = tl.exp(-xd)
    silu = xd / (1.0 + neg_ex)

    res = (gelu + silu).to(xr.dtype)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 256
        nprog = triton.cdiv(numel, BLOCK_SIZE)
        nprog = min(nprog, 65535)
        _gelu_silu_kernel[(nprog,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
