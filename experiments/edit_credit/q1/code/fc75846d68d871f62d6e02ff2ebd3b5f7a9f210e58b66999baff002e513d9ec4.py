import torch
import triton
import triton.language as tl


@triton.jit
def _eq_ge_kernel(x_ptr, y_ptr, eq_ptr, ge_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq = (x == y)
    ge = (x >= y)
    tl.store(eq_ptr + offs, eq, mask=mask)
    tl.store(ge_ptr + offs, ge, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        result1 = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        result2 = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _eq_ge_kernel[grid](x, y, result1, result2, n_elements, BLOCK=BLOCK)
        return result1, result2
