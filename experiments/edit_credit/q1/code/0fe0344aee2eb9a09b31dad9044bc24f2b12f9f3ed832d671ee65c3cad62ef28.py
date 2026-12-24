import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_kernel(rx, iy, e):
    p = tl.program_id(0)
    r = tl.load(rx + p).to(tl.float32)
    i = tl.load(iy + p).to(tl.float32)
    mag = tl.sqrt(r * r + i * i)
    tl.store(e + p, tl.exp(mag))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        xr = x.real.contiguous()
        xi = x.imag.contiguous()
        n = xr.numel()
        e = torch.empty((n,), dtype=torch.float32, device=dev)
        _abs_exp_kernel[(n,)](xr, xi, e)
        return e.view(x.shape)
