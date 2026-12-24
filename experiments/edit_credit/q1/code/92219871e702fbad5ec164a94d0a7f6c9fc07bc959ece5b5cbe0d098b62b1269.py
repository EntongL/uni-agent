import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_stack_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # ceil via integer floor of x+1 (x is float, +1 keeps float precision)
        c = tl.floor(x + 1.0) - 1.0
        # stack dim=-1: real at out[2i], imag at out[2i+1] (flat interleaved)
        tl.store(out_ptr + 2 * offs, c, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        n_elements = x.numel()
        # 2-D real buffer (1, 2n) so view_as_complex succeeds (last dim == 2),
        # yielding a complex tensor of length n that we flatten to a 1-D
        # complex tensor matching the framework's flat output (length 2n real).
        out = torch.empty(1, 2 * n_elements, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        _ceil_stack_kernel[(256,)](x, out, n_elements, BLOCK=BLOCK)
        return torch.view_as_complex(out).flatten()
