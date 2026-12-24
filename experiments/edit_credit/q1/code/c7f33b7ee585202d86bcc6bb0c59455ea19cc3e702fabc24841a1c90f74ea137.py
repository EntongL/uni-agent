import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem2_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    step = npg * BLOCK_SIZE
    while base < n_elements:
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < n_elements
        xx = tl.load(x_ptr + offs, mask=m, other=0.0)
        xx64 = xx.to(tl.float64)
        lg = tl.log2(xx64)
        lg2 = lg * 2.0
        fl = tl.floor(lg2)
        fr = lg2 - fl
        out = fr * 0.5
        tl.store(y_ptr + offs, out.to(y_ptr.dtype.element_ty), mask=m)
        base += step


def _launch(x):
    n = x.numel()
    if n == 0:
        return x.clone()
    xf = x.reshape(-1)
    y = torch.empty_like(xf)
    _log2_rem2_kernel[(256,)](xf, y, n, BLOCK_SIZE=1024)
    return y.reshape(x.shape)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _launch(x)
