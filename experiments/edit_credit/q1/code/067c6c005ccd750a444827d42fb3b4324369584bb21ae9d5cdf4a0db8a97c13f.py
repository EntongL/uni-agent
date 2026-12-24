import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(x_ptr, out_ptr, L, C, out_L, K, stride, dilation, KBLK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * L
    obase = (n * C + c) * out_L
    for o in tl.range(0, out_L, num_stages=1):
        pos = o * stride + tl.arange(0, KBLK) * dilation - dilation
        mask = (pos >= 0) & (pos < L)
        vals = tl.load(x_ptr + base + pos, mask=mask, other=float('-inf'))
        m = tl.max(vals, 0)
        s = tl.sqrt(m)
        tl.store(out_ptr + obase + o, s)


def _run(x, kernel_size, stride, padding, dilation):
    N, C, L = x.shape
    out_L = (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    x = x.contiguous()
    out = torch.empty((N, C, out_L), dtype=x.dtype, device=x.device)
    grid = (N, C)
    _sqrt_maxpool1d_kernel[grid](x, out, L, C, out_L, kernel_size, stride, dilation,
                                 KBLK=kernel_size)
    return out


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        return _run(x, self.kernel_size, self.stride, self.padding, self.dilation)
