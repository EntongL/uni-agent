import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, m_ptr, out_ptr,
                               batch_size, height, width,
                               BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one batch element: transpose (height,width)->(width,height) * m
    # x is (batch, height, width); out is (batch, width, height)
    b = pid
    # loop over tiles of the (width, height) output
    for h0 in range(0, height, BLOCK_H):
        for w0 in range(0, width, BLOCK_W):
            h_idx = h0 + tl.arange(0, BLOCK_H)
            w_idx = w0 + tl.arange(0, BLOCK_W)
            # load x tile: x[b, h_idx, w_idx] shape (BLOCK_H, BLOCK_W)
            x_tile = tl.load(x_ptr + b * height * width
                             + h_idx[:, None] * width + w_idx[None, :])
            # transpose -> (BLOCK_W, BLOCK_H)
            x_t = tl.trans(x_tile)
            # load m tile: m[b, w_idx, h_idx] shape (BLOCK_W, BLOCK_H)
            m_tile = tl.load(m_ptr + b * width * height
                             + w_idx[:, None] * height + h_idx[None, :])
            result = x_t * m_tile
            # store out[b, w_idx, h_idx]
            tl.store(out_ptr + b * width * height
                     + w_idx[:, None] * height + h_idx[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = x.contiguous()
        batch_size, height, width = x.shape
        out = torch.empty((batch_size, width, height), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (batch_size,)
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            batch_size, height, width,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
