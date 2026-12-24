import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    r = x - dividend * tl.floor(x / dividend)
    result = r >= divisor
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
