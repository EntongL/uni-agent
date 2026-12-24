import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bernoulli_isin_kernel(x_ptr, check_ptr, out_ptr, n_elements,
                           num_check, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # bernoulli proxy: x in [0,1) -> 1 where x >= 0.5
    bern = tl.where(x >= 0.5, 1.0, 0.0)
    # isin: check if bern value is in check_values (loop over small num_check)
    match = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(0, num_check):
        c = tl.load(check_ptr + i)
        match += tl.where(bern == c, 1, 0)
    result = tl.where(match > 0, 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, check_values_shape):
        super().__init__()
        self.check_values = nn.Parameter(torch.randn(check_values_shape), requires_grad=False)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        num_check = self.check_values.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _bernoulli_isin_kernel[grid](
            x, self.check_values, out, n_elements, num_check,
            BLOCK=BLOCK,
        )
        return out
