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
    htile = tl.program_id(2)
    dtile = tl.program_id(3)
    q = c // S
    r = c - q * S

    offs_ct = tl.arange(0, CTILE)
    offs_dt = tl.arange(0, DTILE)
    f = dtile * DTILE + offs_dt
    hh = htile * CTILE + offs_ct
    m = (f < D) & (hh < h)

    src = b * D * h + q * c_in + r * h + f * h + hh
    x = tl.load(X + src, mask=m, other=0.0)
    y = tl.ceil(x)

    dst = b * c_out * h + c * h + f * h + hh
    tl.store(Y + dst, y, mask=m)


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

        out = torch.empty_like(x)

        CTILE = 64
        DTILE = 64
        grid = (b, c_out, (h + CTILE - 1) // CTILE, (D + DTILE - 1) // DTILE)
        _ceil_split_cat_kernel[grid](
            x, out,
            c_in, c_out,
            S, h, D,
            CTILE=CTILE,
            DTILE=DTILE,
        )
        return out
