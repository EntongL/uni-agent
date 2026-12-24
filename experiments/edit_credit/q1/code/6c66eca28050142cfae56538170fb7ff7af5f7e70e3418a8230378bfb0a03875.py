import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, m_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    m = tl.min(vals, 0)
    tl.store(m_ptr, m)


@triton.jit
def _rad2_kernel(m_ptr, out_ptr, ratio):
    m = tl.load(m_ptr)
    r = tl.full((), 1, tl.float32) * ratio
    val = (m * (3.14159265358979323846 / 180.0)) / r
    tl.store(out_ptr, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device
        ratio = float(self.reduction_ratio)
        m = torch.empty((), device=dev, dtype=x.dtype)
        out = torch.empty((), device=dev, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_kernel[grid](x, m, n, BLOCK_SIZE=BLOCK_SIZE)
        _rad2_kernel[(1,)](m, out, ratio)
        return out
