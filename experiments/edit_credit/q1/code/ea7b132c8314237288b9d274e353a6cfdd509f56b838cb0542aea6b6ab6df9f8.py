import torch
import torch.nn as nn
import triton
import triton.language as tl


# erf(x) approximation, Abramowitz & Stegun 7.1.26 (max |err| ~ 1.5e-7).
# Works in fp32; sufficient for elementwise actv composite correctness tolerance.
@triton.jit
def _erf_hi(azk):
    a1 = 0.254829592
    a2 = -0.284496336
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    t = 1.0 / (1.0 + p * azk)
    poly = ((((a5 * t + a4) * t) + a3) * t + a2) * t + a1
    return 1.0 - poly * t * tl.exp(-(azk * azk))


@triton.jit
def _gelu_silu_kernel(inp_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask)
    xf = x.to(tl.float32)

    inv_sqrt2 = 1.4142135623730951
    zk = xf / inv_sqrt2
    sign = tl.where(zk < 0, -1.0, 1.0)
    azk = tl.abs(zk)
    erf_zk = sign * _erf_hi(azk)

    gelu = 0.5 * xf * (1.0 + erf_zk)
    silu = xf * tl.sigmoid(xf)

    res = (gelu + silu).to(x.dtype)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(numel, BLOCK_SIZE)
        nprog = min(nprog, 65535)
        _gelu_silu_kernel[(nprog,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
