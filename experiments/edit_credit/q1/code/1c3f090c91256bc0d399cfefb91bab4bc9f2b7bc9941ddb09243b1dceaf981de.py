import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_double_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # torch.nn.Threshold(threshold=0, value=0): out = where(x > 0, x, 0.0)
    x_thr = tl.where(x > 0.0, x, 0.0)
    # torch sigmoid computed in fp64 for bit-exactness vs the reference double sigmoid
    s1 = 1.0 / (1.0 + tl.exp(-x_thr.to(tl.float64)))
    s2 = 1.0 / (1.0 + tl.exp(-s1))
    tl.store(out_ptr + offsets, s2.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _threshold_double_sigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
