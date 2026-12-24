import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_f32(v):
    # Stable fp32 sigmoid via libdevice exp (validated accurate on this backend),
    # branch on sign to avoid overflow in exp for large |v|.
    r = tl.where(v >= 0,
                 1.0 / (1.0 + tl.exp(-v)),
                 tl.exp(v) / (1.0 + tl.exp(v)))
    return r


@triton.jit
def _gelu_silu_kernel(inp_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xr = tl.load(inp_ptr + offs, mask=mask)
    xf = xr.to(tl.float32)

    # GELU (erf form, PyTorch default approximate='none'):
    #   0.5 * x * (1 + erf(x / sqrt(2)))
    et = tl.erf(xf * 0.70710678118654752440)
    gelu = 0.5 * xf * (1.0 + et)

    # SiLU: x * sigmoid(x), sigmoid computed explicitly from exp (not tl.sigmoid).
    silu = xf * _sigmoid_f32(xf)

    res = (gelu + silu).to(xr.dtype)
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
