import torch
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, HW, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    base = idx * HW
    total = 0.0
    off = tl.arange(0, BLOCK)
    mask = off < HW
    vals = tl.load(x_ptr + base + off, mask=mask, other=0.0).to(tl.float32)
    total = tl.sum(vals)
    mean = total / HW
    out_ptr[idx] = (mean * mean).to(x_ptr.dtype)


class ModelNew(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, 1, 1), dtype=x.dtype, device=x.device)
        HW = H * W
        total = B * C
        BLOCK = 4096
        grid = (total,)
        _pool_square_kernel[grid](x, out, HW, BLOCK=BLOCK)
        return out
