import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_elem_kernel(
    re_in, im_in, out_ptr,
):
    r = tl.load(re_in).to(tl.float32)
    i = tl.load(im_in).to(tl.float32)
    m = tl.sqrt(r * r + i * i)
    y = tl.exp(m)
    tl.store(out_ptr, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        if n == 0:
            return torch.empty(x.shape, dtype=torch.float32, device=x.device)
        xflat = x.reshape(-1)
        re_in = xflat.real.contiguous()
        im_in = xflat.imag.contiguous()
        out_flat = torch.empty((n,), dtype=torch.float32, device=x.device)
        _abs_exp_elem_kernel[(n,)](re_in, im_in, out_flat)
        return out_flat.view(x.shape)
