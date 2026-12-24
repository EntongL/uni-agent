import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_params_kernel(
    x_ptr, out_ptr,
    p0, p1, p2, p3, p4,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e = tl.exp(2.0 * x)
    y = (e - 1.0) / (e + 1.0)
    y = y + p0 + p1 + p2 + p3 + p4
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        out = torch.empty_like(x)
        x_2d = x.reshape(-1)
        out_2d = out.reshape(-1)
        n_elements = x_2d.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        p0 = self.param_list[0].item()
        p1 = self.param_list[1].item()
        p2 = self.param_list[2].item()
        p3 = self.param_list[3].item()
        p4 = self.param_list[4].item()
        _tanh_add_params_kernel[grid](
            x_2d, out_2d,
            p0, p1, p2, p3, p4,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view_as(x)
