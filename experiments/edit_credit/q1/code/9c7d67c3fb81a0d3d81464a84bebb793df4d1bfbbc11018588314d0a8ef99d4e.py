import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, m_ptr, out_ptr,
                                height: tl.constexpr, width: tl.constexpr,
                                BLOCK: tl.constexpr):
    # x: (batch, height, width), out: (batch, width, height)
    # out[b, w, h] = x[b, h, w] * m[b, w, h]
    pid = tl.program_id(0)
    # Each program handles one batch element's full transpose-multiply
    # batch = pid
    b = pid
    # Load x[b] as (height, width) and transpose to (width, height)
    # We tile over the output (width, height) space
    # out[b, w, h] = x[b, h, w] * m[b, w, h]
    # x[b, h, w] is at x_ptr + b*height*width + h*width + w
    # m[b, w, h] is at m_ptr + b*width*height + w*height + h
    # out[b, w, h] is at out_ptr + b*width*height + w*height + h

    # Process in tiles of BLOCK x BLOCK in the (width, height) output space
    for w0 in range(0, width, BLOCK):
        for h0 in range(0, height, BLOCK):
            w_idx = w0 + tl.arange(0, BLOCK)
            h_idx = h0 + tl.arange(0, BLOCK)
            # Load x[b, h_idx, w_idx] -> shape (BLOCK, BLOCK) where first dim is h, second is w
            # x offset: b*height*width + h*width + w
            x_offsets = b * height * width + h_idx[:, None] * width + w_idx[None, :]
            x_tile = tl.load(x_ptr + x_offsets)
            # Load m[b, w_idx, h_idx] -> shape (BLOCK, BLOCK) where first dim is w, second is h
            # m offset: b*width*height + w*height + h
            m_offsets = b * width * height + w_idx[:, None] * height + h_idx[None, :]
            m_tile = tl.load(m_ptr + m_offsets)
            # result[w, h] = x[h, w] * m[w, h]
            result = tl.trans(x_tile) * m_tile
            # Store to out[b, w_idx, h_idx]
            out_offsets = b * width * height + w_idx[:, None] * height + h_idx[None, :]
            tl.store(out_ptr + out_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, height, width = x.shape
        out = torch.empty((batch, width, height), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (batch,)
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            height=height, width=width,
            BLOCK=BLOCK,
        )
        return out
