import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Threshold(threshold=0, value=0): out = x if x > 0 else 0  => max(x, 0)
    xt = tl.where(x > 0, x, 0.0)
    # sigmoid
    s1 = tl.sigmoid(xt)
    # sigmoid2
    s2 = tl.sigmoid(s1)
    tl.store(out_ptr + offs, s2, mask=mask)


def _launch(x, out):
    n_elements = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _threshold_sigmoid_sigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        out = torch.empty_like(x)
        _launch(x, out)
        return out
