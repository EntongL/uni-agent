import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, m_ptr, out_ptr,
                               height: tl.constexpr, width: tl.constexpr,
                               TILE_H: tl.constexpr, TILE_W: tl.constexpr):
    pid = tl.program_id(0)
    # output is (batch, width, height); x is (batch, height, width)
    # out[b, w, h] = x[b, h, w] * m[b, w, h]
    # Tile over the (width, height) output plane for a given batch.
    num_w_tiles = width // TILE_W
    b = pid // num_w_tiles
    w_tile = (pid % num_w_tiles) * TILE_W

    h_off = tl.arange(0, TILE_H)
    w_off = tl.arange(0, TILE_W)

    # load x tile: x[b, h, w] for h in [0,TILE_H), w in [w_tile, w_tile+TILE_W)
    # x shape (batch, height, width); here height==TILE_H (32)
    x_tile = tl.load(x_ptr + b * height * width
                      + h_off[:, None] * width
                      + (w_tile + w_off)[None, :])
    # m shape (batch, width, height): m[b, w, h]
    m_tile = tl.load(m_ptr + b * width * height
                      + (w_tile + w_off)[None, :] * height
                      + h_off[:, None])
    result = x_tile * m_tile
    # store to out[b, w, h]
    tl.store(out_ptr + b * width * height
             + (w_tile + w_off)[None, :] * height
             + h_off[:, None], result)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = torch.transpose(x, self.dim0, self.dim1)
        out = torch.empty_like(x)
        batch, width, height = x.shape
        TILE_H = 32
        TILE_W = 32
        num_w_tiles = width // TILE_W
        grid = (batch * num_w_tiles,)
        _transpose_multiply_kernel[(grid,)](
            x, self.multiply_tensor, out,
            height=height, width=width,
            TILE_H=TILE_H, TILE_W=TILE_W,
        )
        return out
