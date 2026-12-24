import torch
import triton
import triton.language as tl


@triton.jit
def _l2_sinc_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask).to(tl.float32)
    d = x - y
    ss = tl.sum(d * d)
    dist = tl.sqrt(ss)
    # torch.sinc(x) = sin(pi*x)/(pi*x)
    u = dist * 3.14159265358979323846264338327950288419716939937510
    out = tl.where(u == 0.0, 1.0, tl.sin(u) / u)
    tl.store(out_ptr, out.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _l2_sinc_kernel[grid](x, y, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
