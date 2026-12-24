import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_silu_kernel(inp_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask)
    xf = x.to(tl.float32)

    # GELU (erf form, PyTorch default approximate='none'):
    #   0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476
    erf_term = tl.erf(xf * inv_sqrt2)
    gelu = 0.5 * xf * (1.0 + erf_term)

    # SiLU: x * sigmoid(x)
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
