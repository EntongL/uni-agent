import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, m_ptr, out_ptr,
                                batch_size, height, width,
                                BLOCK: tl.constexpr):
    # out shape: (height, batch_size, width)
    # out[h, b, w] = x[b, h, w] * m[b, w, h]
    # x shape: (batch_size, height, width)
    # m shape: (batch_size, width, height)
    #
    # Tile over (b, h) pairs, vectorize over w
    # Each program handles one (b, h) row of width elements
    pid = tl.program_id(0)
    # pid maps to (b, h) pair: b = pid // height, h = pid % height
    b = pid // height
    h = pid % height

    # w indices: 0..width-1
    w_offsets = tl.arange(0, BLOCK)
    w_mask = w_offsets < width

    # x[b, h, w] for w in 0..width-1
    x_val = tl.load(x_ptr + (b * height + h) * width + w_offsets, mask=w_mask, other=0)
    # m[b, w, h] for w in 0..width-1
    m_val = tl.load(m_ptr + (b * width + w_offsets) * height + h, mask=w_mask, other=0)
    # out[h, b, w]
    tl.store(out_ptr + (h * batch_size + b) * width + w_offsets, x_val * m_val, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x_t = torch.transpose(x, self.dim0, self.dim1)
        out = torch.empty(x_t.shape, device=x.device, dtype=x.dtype)
        batch_size = x_t.shape[0]
        height = x_t.shape[1]
        width = x_t.shape[2]
        BLOCK = triton.next_power_of_2(width)
        grid = (batch_size * height,)
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            batch_size, height, width,
            BLOCK=BLOCK,
        )
        return out
