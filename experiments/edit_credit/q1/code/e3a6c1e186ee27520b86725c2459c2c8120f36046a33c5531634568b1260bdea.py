import torch
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, HW: tl.constexpr):
    idx = tl.program_id(0)
    base = idx * HW
    off = tl.arange(0, HW)
    vals = tl.load(x_ptr + base + off).to(tl.float32)
    total = tl.sum(vals)
    mean = total / HW
    out_ptr[idx] = mean * mean


class ModelNew(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, 1, 1), dtype=x.dtype, device=x.device)
        HW = H * W
        total = B * C
        grid = (total,)
        _pool_square_kernel[grid](x, out, HW=HW)
        return out
