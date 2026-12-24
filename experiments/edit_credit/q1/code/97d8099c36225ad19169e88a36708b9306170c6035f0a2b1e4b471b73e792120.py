import torch
import triton
import triton.language as tl


@triton.jit
def _axb_kernel(x_ptr, a_ptr, b_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    x = tl.load(x_ptr + offs, mask=mask)
    y = (x - a) * b
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        a = self.a
        b = self.b
        out = torch.empty_like(x)
        n_elem = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (256,)
        _axb_kernel[grid](x_flat, a, b, out_flat, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.tensor(10.0)]


def get_init_inputs():
    a = torch.tensor(3.0)
    b = torch.tensor(2.0)
    return [a, b]
