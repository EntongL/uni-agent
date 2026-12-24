import torch
import triton
import triton.language as tl


@triton.jit
def _thr_sig_sig_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Threshold(threshold=0, value=0): out = x if x > 0 else 0
    xt = tl.where(x > 0, x, 0.0)
    s1 = tl.sigmoid(xt)
    s2 = tl.sigmoid(s1)
    tl.store(out_ptr + offsets, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _thr_sig_sig_kernel[(grid,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
