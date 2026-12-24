import torch
import triton
import triton.language as tl


@triton.jit
def _eq_isinf_kernel(X, Y, E, I, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    equal = x == y
    is_inf = tl.abs(x) == float("inf")
    tl.store(E + offs, equal, mask=mask)
    tl.store(I + offs, is_inf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        equal = torch.empty_like(x, dtype=torch.bool)
        is_inf = torch.empty_like(x, dtype=torch.bool)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_isinf_kernel[grid](x, y, equal, is_inf, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return equal, is_inf
