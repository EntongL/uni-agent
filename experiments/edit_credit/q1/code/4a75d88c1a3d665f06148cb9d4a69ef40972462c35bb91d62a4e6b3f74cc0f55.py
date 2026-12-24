import torch
import triton
import triton.language as tl


@triton.jit
def _thr_sig_sig_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Threshold(threshold=0, value=0): y = x if x > 0 else 0
    x = tl.where(x > 0, x, 0.0)
    # sigmoid twice
    s1 = tl.sigmoid(x)
    s2 = tl.sigmoid(s1)
    tl.store(out_ptr + offs, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = int(x.numel())
        BLOCK_SIZE = 256
        grid_size = int(triton.cdiv(n_elements, BLOCK_SIZE))
        _thr_sig_sig_kernel[(grid_size,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
