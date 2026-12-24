import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice


@triton.jit
def _acos_clamp_min_kernel(X, OUT, min_value, NE, BS: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BS
    offs = base + tl.arange(0, BS)
    m = offs < NE
    x = tl.load(X + offs, mask=m, other=0.0)
    x = x + 0.0
    y = libdevice.acos(x)
    y = tl.maximum(y, min_value)
    tl.store(OUT + offs, y, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        NE = x.numel()
        BS = 1024
        nb = (NE + BS - 1) // BS
        grid = (nb,)
        _acos_clamp_min_kernel[grid](x.reshape(-1), out.reshape(-1), float(self.min_value), NE, BS=BS)
        return out
