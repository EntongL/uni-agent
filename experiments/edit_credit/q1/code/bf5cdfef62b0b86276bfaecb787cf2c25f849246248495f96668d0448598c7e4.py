import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tld


@triton.jit
def _expm1_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    # expm1(x) = exp(x) - 1, then acos of that
    em1 = tld.expm1(x)
    y = tld.acos(em1)
    tl.store(Y + block_offset, y, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _expm1_acos_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
