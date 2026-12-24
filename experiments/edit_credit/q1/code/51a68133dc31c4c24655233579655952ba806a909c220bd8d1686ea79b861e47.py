import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, elem_ptr, out_ptr, N, E, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 6.0)
    matched = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    for e in tl.static_range(E):
        ev = tl.load(elem_ptr + e)
        matched = matched | (x == ev)
    out = tl.where(mask, matched, 0)
    tl.store(out_ptr + offs, out)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.relu6 = nn.ReLU6()
        self.isin_elements = nn.Parameter(torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        E = self.isin_elements.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu6_isin_kernel[grid](x, self.isin_elements, out, N, tl.constexpr(E), BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
