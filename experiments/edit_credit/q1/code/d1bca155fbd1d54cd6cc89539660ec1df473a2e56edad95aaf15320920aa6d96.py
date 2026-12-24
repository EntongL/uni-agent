import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp(RE, IM, OP, N, BM: tl.constexpr, G: tl.constexpr):
    pid = tl.program_id(0)
    o = tl.arange(0, BM)
    start = pid * BM
    while start < N:
        i = start + o
        m = i < N
        re = tl.load(RE + i, mask=m)
        im = tl.load(IM + i, mask=m)
        r = tl.sqrt(re * re + im * im)
        y = tl.exp(r)
        tl.store(OP + i, y, mask=m)
        start += G * BM


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        scalar = (x.dim() == 0)
        if scalar:
            x = x.reshape(1)
        if not x.is_contiguous():
            x = x.contiguous()
        N = x.numel()
        dev = x.device
        re = x.real.contiguous()
        im = x.imag.contiguous()
        sd = re.dtype
        OP = torch.empty((N,), device=dev, dtype=sd)
        if N > 0:
            BM = 1024
            G = 256
            _abs_exp[(G,)](re, im, OP, N, BM, G)
        out = OP.reshape(x.shape)
        if scalar:
            out = out.reshape(())
        return out


def get_inputs():
    return []


def get_init_inputs():
    return []
