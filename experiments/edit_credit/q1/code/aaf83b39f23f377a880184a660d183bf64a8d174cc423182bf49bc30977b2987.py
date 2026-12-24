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
    # torch.nn.Threshold(threshold=0, value=0): keep x if x > 0 else 0
    x = tl.where(x > 0.0, x, 0.0)
    # sigmoid
    x = 1.0 / (1.0 + tl.exp(-x))
    # sigmoid again
    x = 1.0 / (1.0 + tl.exp(-x))
    tl.store(y_ptr + offsets, x, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        x_1d = x.view(-1)
        n_elements = x_1d.numel()
        y = torch.empty_like(x_1d)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _threshold_sigmoid_sigmoid_kernel[grid](x_1d, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
