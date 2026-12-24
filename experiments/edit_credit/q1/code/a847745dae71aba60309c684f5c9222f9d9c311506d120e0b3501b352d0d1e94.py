import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(x_ptr, p0, p1, p2, p3, p4, out_ptr, n_elements,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)

    y = y + tl.load(p0)
    y = y + tl.load(p1)
    y = y + tl.load(p2)
    y = y + tl.load(p3)
    y = y + tl.load(p4)

    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty((n_elements,), dtype=x.dtype, device=x.device)

        p = self.param_list
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_add_kernel[grid](
            x, p[0], p[1], p[2], p[3], p[4], out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(x.shape)
