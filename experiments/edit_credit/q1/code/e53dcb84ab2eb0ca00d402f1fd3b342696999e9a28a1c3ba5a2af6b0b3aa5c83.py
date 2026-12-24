import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_sigmoid_kernel(X_ptr, Y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X_ptr + offs, mask=mask)
    # Threshold(threshold=0, value=0): out = x if x > 0 else 0  (i.e. ReLU)
    xr = tl.where(x > 0, x, 0.0)
    # Sigmoid twice
    s1 = 1.0 / (1.0 + tl.exp(-xr))
    s2 = 1.0 / (1.0 + tl.exp(-s1))
    tl.store(Y_ptr + offs, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _threshold_sigmoid_sigmoid_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
