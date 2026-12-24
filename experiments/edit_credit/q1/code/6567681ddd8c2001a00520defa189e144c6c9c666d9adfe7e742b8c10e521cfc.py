import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(X, Y,
                           d_size, h_size,
                           S, c_in, c_out,
                           TILE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hpid = tl.program_id(2)
    q = c // S
    r = c - q * S

    hbase = hpid * TILE
    offs_h = hbase + tl.arange(0, TILE)
    offs_f = tl.arange(0, d_size)

    src_ptrs = X + b * d_size * h_size + q * c_in + r * h_size \
        + offs_f[:, None] * h_size + offs_h[None, :]
    m = (offs_f[:, None] < d_size) & (offs_h[None, :] < h_size)
    x = tl.load(src_ptrs, mask=m, other=0.0)
    y = tl.ceil(x)

    dst_ptrs = Y + b * c_out * h_size + c * h_size \
        + offs_f[:, None] * h_size + offs_h[None, :]
    tl.store(dst_ptrs, y, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        S = self.split_size_or_sections
        d = self.num_channels
        nd = x.ndim
        b = x.shape[0]
        h = x.shape[-1]
        d_size = x.shape[d + 1] if (d + 1) < nd else 1
        c_in = x.shape[d]
        c_out = c_in // S * S

        out = torch.empty_like(x)

        h_tiles = (h + 63) // 64
        grid = (b, c_out, h_tiles)
        _ceil_split_cat_kernel[grid](
            x, out,
            d_size, h,
            S, c_in, c_out,
            TILE=64,
        )
        return out
