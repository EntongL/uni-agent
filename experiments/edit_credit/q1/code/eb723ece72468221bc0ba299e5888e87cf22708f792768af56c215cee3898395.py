import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, isin_ptr, out_ptr, numel, BLOCK: tl.constexpr, ISIN_LEN: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # ReLU6: clamp to [0, 6]
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    # isin: check if x is in isin_elements
    isin_vals = tl.load(isin_ptr + tl.arange(0, ISIN_LEN))
    # compare x against each isin element
    result = tl.zeros((BLOCK,), dtype=torch.int32)
    for i in tl.range(0, ISIN_LEN):
        elem = tl.load(isin_ptr + i)
        result = tl.where(x == elem, 1, result)
    out = result.to(tl.int8)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _relu6_isin_kernel[grid](x, self.isin_elements, out, numel, BLOCK=BLOCK, ISIN_LEN=self.isin_elements.shape[0])
        return out
