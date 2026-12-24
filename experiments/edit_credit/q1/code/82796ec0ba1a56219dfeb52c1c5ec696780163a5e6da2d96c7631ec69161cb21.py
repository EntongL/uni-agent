import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, isin_ptr, out_ptr, numel, num_isin, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    isin_offs = tl.arange(0, BLOCK)
    isin_vals = tl.load(isin_ptr + isin_offs, mask=isin_offs < num_isin, other=0.0)
    # compare x (BLOCK,) against isin_vals (BLOCK,) -> find any match
    # reshape: x as (BLOCK,1), isin as (1,BLOCK)
    x_col = tl.reshape(x, (BLOCK, 1))
    isin_row = tl.reshape(isin_vals, (1, BLOCK))
    match = tl.sum(tl.where(x_col == isin_row, 1, 0), axis=1) > 0
    result = tl.where(match, 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        numel = x.numel()
        BLOCK = 256
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _relu6_isin_kernel[grid](x, self.isin_elements, out, numel, self.isin_elements.numel(), BLOCK=BLOCK)
        return out
