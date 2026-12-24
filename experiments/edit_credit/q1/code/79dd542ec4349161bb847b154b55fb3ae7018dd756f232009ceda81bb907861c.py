import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(x_ptr, m_ptr, out_ptr, W, H, BLOCK: tl.constexpr):
    # output[b, w, h] = x[b, h, w] * m[b, w, h]
    # flat output index over (batch, W, H)
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.num_programs(0) * BLOCK
    # each program handles a tile; use grid-stride over output elements
    b = flat // (W * H)
    rem = flat % (W * H)
    w = rem // H
    h = rem % H
    # x[b, h, w]
    x_val = tl.load(x_ptr + b * (H * W) + h * W + w)
    m_val = tl.load(m_ptr + b * (W * H) + w * H + h)
    tl.store(out_ptr + flat, x_val * m_val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = torch.nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        batch_size, H, W = x.shape
        out = torch.empty((batch_size, W, H), device=x.device, dtype=x.dtype)
        total = batch_size * W * H
        BLOCK = 1024
        grid = (total // BLOCK,)
        _transpose_mul_kernel[grid](x, self.multiply_tensor, out, W, H, BLOCK=BLOCK)
        return out
