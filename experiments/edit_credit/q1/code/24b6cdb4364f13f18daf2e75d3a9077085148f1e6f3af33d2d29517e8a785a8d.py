import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_sigmoid_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, 0.0)              # Threshold(threshold=0, value=0) == relu
    x = tl.sigmoid(x)                   # first Sigmoid
    x = tl.sigmoid(x)                   # second Sigmoid
    tl.store(y_ptr + offsets, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        y = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _threshold_sigmoid_sigmoid_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
