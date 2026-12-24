import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(
    x_ptr, m_ptr, out_ptr,
    B, H, W,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK
    idx = base + tl.arange(0, BLOCK)
    # out is B x H x W; element idx maps to b, h, w (h-major within batch)
    b = idx // (H * W)
    rem = idx % (H * W)
    h = rem // W
    w = rem % W
    # out[b,h,w] = x[b,w,h] * m[b,h,w]
    x_val = tl.load(x_ptr + (b * H + w) * W + h)
    m_val = tl.load(m_ptr + idx)
    tl.store(out_ptr + idx, x_val * m_val)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        m = self.multiply_tensor.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        BLOCK = 128
        grid = (B * HW // BLOCK,)
        _transpose_mul_kernel[grid](x, m, out, B, H, W, BLOCK=BLOCK)
        return out
