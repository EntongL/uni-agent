import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Threshold(threshold=0, value=0): x > 0 ? x : 0  (relu)
    x = tl.where(x > 0, x, 0.0)
    # sigmoid
    x = tl.sigmoid(x)
    # sigmoid again
    x = tl.sigmoid(x)
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super(ModelNew, self).__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        out = torch.empty_like(x)
        x_1d = x.contiguous()
        out_1d = out.view(-1)
        n_elements = x_1d.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _threshold_sigmoid_kernel[grid](x_1d, out_1d, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
