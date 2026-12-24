import torch
import triton
import triton.language as tl


@triton.jit
def _log2_remainder_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    ln2 = tl.constexpr(0.69314718055994530942)
    log2x = tl.log(x) / ln2
    two = 2.0
    r = log2x - tl.floor(log2x / two) * two
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_remainder_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
