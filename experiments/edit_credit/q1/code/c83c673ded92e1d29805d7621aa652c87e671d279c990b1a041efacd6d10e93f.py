import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # NaN is the only value not equal to itself.
    isnan = (x != x)
    tl.store(Y + offs, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
