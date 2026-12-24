import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice as _cann_libdevice


@triton.jit
def _acos_clamp_min_kernel(X, Y, MINV, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    a = _cann_libdevice.acos(x)
    r = tl.maximum(a, MINV)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, float(self.min_value), n, BLOCK_SIZE=BLOCK_SIZE)
        return out
