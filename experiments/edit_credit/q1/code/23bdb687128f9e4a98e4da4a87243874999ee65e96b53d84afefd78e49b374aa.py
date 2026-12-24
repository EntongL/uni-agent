import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_sigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Threshold(threshold=0, value=0): x if x > 0 else 0
    x = tl.where(x > 0, x, 0.0)
    # sigmoid
    x = 1.0 / (1.0 + tl.exp(-x))
    # sigmoid again
    x = 1.0 / (1.0 + tl.exp(-x))
    tl.store(y_ptr + offsets, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _threshold_sigmoid_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
