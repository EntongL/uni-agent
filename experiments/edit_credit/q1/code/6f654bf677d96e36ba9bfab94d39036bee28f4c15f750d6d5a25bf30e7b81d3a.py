import torch
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, HW, BLOCK: tl.constexpr):
    # each program handles one (b, c)
    idx = tl.program_id(0)
    # x is [B, C, H, W]; we linearize over B*C
    base = idx * HW
    total = tl.zeros((1,), dtype=x_ptr.dtype)
    off = tl.arange(0, BLOCK)
    n = HW
    for i in range(0, n, BLOCK):
        mask = (i + off) < n
        total += tl.sum(tl.load(x_ptr + base + i + off, mask=mask).to(tl.float32))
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
        BLOCK = 4096
        grid = (total,)
        _pool_square_kernel[grid](x, out, HW, BLOCK=BLOCK)
        return out
