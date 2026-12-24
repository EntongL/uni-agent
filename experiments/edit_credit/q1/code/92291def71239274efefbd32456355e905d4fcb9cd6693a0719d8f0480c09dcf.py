import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    isneg = tl.where(x == float("-inf"), 1.0, 0.0)
    y = tl.math.tanh(isneg)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _isneginf_tanh_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
