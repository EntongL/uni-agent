import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(X, Y,
                           c_in, c_out,
                           S, h, D,
                           CTILE: tl.constexpr,
                           DTILE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    dtile = tl.program_id(2)
    q = c // S
    r = c - q * S

    offs_h = tl.arange(0, CTILE)
    offs_d = dtile * DTILE + tl.arange(0, DTILE)

    # Transposed tile in (d, h). Load rows = contiguous h-rows of the SAME d
    # (offsets base + offs_h, stride 1) so the tile is contiguous and the only
    # masked dim (row<h) is the contiguous last dim -- Triton's canonical masked
    # pattern (masked-out lanes are 0-padded in the contiguous dim).
    base = b * D * h + q * c_in + r * h + offs_d[None, :] * h
    x = tl.load(X + base + offs_h[:, None], mask=(offs_h < h)[None, :], other=0.0)
    y = tl.ceil(x)
    # y[d,h]; write the (h,d) tile transposed back, contiguous along h (stride 1).
    yt = tl.trans(y)  # (h, d)
    dst = b * c_out * h + c * h + offs_h[None, :] * h + offs_d[:, None]
    tl.store(Y + dst, yt, mask=(offs_h < h)[:, None] & (offs_d < D)[None, :])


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
        D = x.shape[d + 1] if (d + 1) < nd else 1
        c_in = x.shape[d]
        c_out = c_in // S * S

        out = torch.zeros(x.shape, dtype=x.dtype, device=x.device)

        CTILE = 32
        DTILE = 32
        grid = (b, c_out, (D + DTILE - 1) // DTILE)
        _ceil_split_cat_kernel[grid](
            x, out,
            c_in, c_out,
            S, h, D,
            CTILE=CTILE,
            DTILE=DTILE,
        )
        return out
