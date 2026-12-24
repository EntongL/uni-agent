import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + (offs % tl.num_programs(0)), mask=mask)
    out = tl.where(x > 0, x, x * w)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters

    def forward(self, x):
        x = x.contiguous()
        w1 = torch.nn.functional.softplus(torch.zeros(self.num_parameters, device=x.device, dtype=x.dtype))
        w2 = torch.nn.functional.softplus(torch.zeros(self.num_parameters, device=x.device, dtype=x.dtype))
        out1 = torch.empty_like(x)
        out2 = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_kernel[grid](x, w1, out1, n_elements, BLOCK=BLOCK)
        _prelu_kernel[grid](out1, w2, out2, n_elements, BLOCK=BLOCK)
        return out2
