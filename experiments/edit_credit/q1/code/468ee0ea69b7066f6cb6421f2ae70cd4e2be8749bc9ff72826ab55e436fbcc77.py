import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Threshold(threshold=0, value=0): out = x if x > 0 else 0  -> relu(x)
    t = tl.maximum(x, 0.0)
    # two chained Sigmoids: 1 / (1 + exp(-t))
    e = tl.exp(-t)
    s1 = 1.0 / (1.0 + e)
    e2 = tl.exp(-s1)
    s2 = 1.0 / (1.0 + e2)
    tl.store(Y + offs, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super(ModelNew, self).__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _threshold_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
