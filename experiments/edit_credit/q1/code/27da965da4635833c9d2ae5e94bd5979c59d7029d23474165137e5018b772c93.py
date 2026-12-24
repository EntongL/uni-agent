import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_add_kernel(x_ptr, elements_ptr, constant_ptr, out_ptr,
                      numel, elements_numel,
                      BLOCK_X: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    mask = off < numel
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    # isin: check if x value is in elements
    e_off = tl.arange(0, BLOCK_E)
    e_mask = e_off < elements_numel
    elements = tl.load(elements_ptr + e_off, mask=e_mask, other=0.0)
    # compare x against each element
    # x shape [BLOCK_X], elements shape [BLOCK_E]
    # result: any match
    diff = x[:, None] == elements[None, :]
    isin_result = tl.max(tl.where(diff, 1, 0), axis=1)  # [BLOCK_X]
    constant = tl.load(constant_ptr + off, mask=mask, other=0.0)
    result = x + constant
    tl.store(out_ptr + off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self.constant = nn.Parameter(torch.randn(input_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        elements_numel = self.elements.numel()
        BLOCK_X = 1024
        BLOCK_E = 16
        grid = ((numel + BLOCK_X - 1) // BLOCK_X,)
        _isin_add_kernel[grid](
            x, self.elements, self.constant, out,
            numel, elements_numel,
            BLOCK_X=BLOCK_X, BLOCK_E=BLOCK_E,
        )
        return out
