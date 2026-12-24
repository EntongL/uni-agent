import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_abs_c16_kernel(EVEN, OUT, n):
    off = tl.program_id(0)
    re = tl.load(EVEN + off * 2)
    im = tl.load(EVEN + off * 2 + 1)
    A = tl.abs(re)
    B = tl.abs(im)
    hi = tl.maximum(A, B)
    lo = tl.minimum(A, B)
    r = tl.where(hi > 0.0, hi * tl.sqrt(1.0 + (lo / hi) * (lo / hi)), 0.0)
    mag2 = tl.fma(r, r, 0.0)
    tl.store(OUT + off, tl.exp(mag2))


def _gate(x, numel):
    if not isinstance(x, torch.Tensor):
        return False
    if x.dtype != torch.complex64:
        return False
    if not x.is_contiguous():
        return False
    if numel < 1:
        return False
    if numel > 2097152:
        return False
    return True


def _run(x, numel):
    numel_py = int(numel)
    dev = x.device
    c16 = x.view(torch.int16)
    c16f = c16.view(torch.float32)
    OUT = torch.empty((numel_py,), dtype=torch.float32, device=dev)
    if numel_py <= 65535:
        _exp_abs_c16_kernel[(numel_py,)](c16f, OUT, numel_py, num_warps=1)
    else:
        _exp_abs_c16_kernel[(numel_py,)](c16f, OUT, numel_py, num_warps=1)
    return OUT


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        if _gate(x, numel):
            OUT = _run(x, numel)
            OUT = OUT.view(x.shape)
            return OUT
        return torch.exp(torch.abs(x))
