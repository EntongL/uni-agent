import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_sigmoid_kernel(x_ptr, out_ptr, values_ptr, n_values, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # isin: check if x is in values_to_check
    found = tl.zeros([BLOCK], dtype=tl.int1)
    for i in range(n_values):
        v = tl.load(values_ptr + i)
        found = found | (x == v)
    result = tl.sigmoid(found.to(tl.float32))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_to_check):
        super().__init__()
        self.values_to_check = nn.Parameter(torch.tensor(values_to_check, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _isin_sigmoid_kernel[grid](
            x, out, self.values_to_check, self.values_to_check.numel(), n_elements,
            BLOCK=BLOCK,
        )
        return out
