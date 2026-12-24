import torch
import triton
import triton.language as tl


@triton.jit
def _exp_sinc_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    ex = tl.exp(x)
    pi_ex = 3.141592653589793 * ex
    # sinc(y) = sin(pi*y)/(pi*y), with sinc(0)=1
    sin_val = tl.sin(pi_ex)
    # avoid division by zero; ex = exp(x) > 0 always, so pi_ex != 0
    res = sin_val / pi_ex
    block_ptr_y = Y + block_offset
    tl.store(block_ptr_y, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE: tl.constexpr = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_sinc_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
