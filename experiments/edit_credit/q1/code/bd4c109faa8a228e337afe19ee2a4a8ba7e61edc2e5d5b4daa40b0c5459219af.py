import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, e_ptr, out_ptr, flag_ptr, E):
    pid = tl.program_id(0)
    hbmax = 0
    for i in tl.range(64, warp_specialize=True):
        xv = tl.load(x_ptr + i + tl.arange(0, 64))
        hv = 0
        for j in tl.range(E, warp_specialize=True):
            if hv == 1:
                break
            ev = tl.load(e_ptr + j)
            hv = tl.where((xv == ev).to(tl.int8), 1, hv)
        hbmax = tl.where(tl.reduce(hv, 0, tl.maximum) == 1, 1, hbmax)
    tl.atomic_xor(flag_ptr + 0, hbmax)
    fv = tl.load(flag_ptr + 0)
    tl.store(out_ptr + 0, (fv == 1).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        xr = x.reshape(-1)
        ev = elements.reshape(-1)
        assert tuple(xr.shape) == (4096,) and tuple(ev.shape) == (128,)
        dev = xr.device
        flag = torch.zeros(1, dtype=torch.int8, device=dev)
        out = torch.zeros(1, dtype=torch.int8, device=dev)
        _isin_any_kernel[(64,)](xr, ev, out, flag, 128)
        return out.to(torch.bool).view(())
