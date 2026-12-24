import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add5_kernel(x_ptr, p0, p1, p2, p3, p4, out_ptr, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)
    # tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
    ex = tl.exp(2.0 * x)
    y = (ex - 1.0) / (ex + 1.0)

    y = y + tl.load(p0)
    y = y + tl.load(p1)
    y = y + tl.load(p2)
    y = y + tl.load(p3)
    y = y + tl.load(p4)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList(
            [nn.Parameter(torch.randn(1)) for _ in range(5)]
        )

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        out = torch.empty_like(x2)
        n_elements = x2.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        p0, p1, p2, p3, p4 = self.param_list
        _tanh_add5_kernel[grid](
            x2, p0, p1, p2, p3, p4, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(orig_shape)
