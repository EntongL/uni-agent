import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(X, Y,
                           c_in, c_out,
                           S, h, D,
                           HTILE: tl.constexpr,
                           DTILE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    htile = tl.program_id(2)
    dtile = tl.program_id(3)
    q = c // S
    r = c - q * S

    offs_h = htile * HTILE + tl.arange(0, HTILE)
    offs_d = dtile * DTILE + tl.arange(0, DTILE)
    # h-dim predicate is (d < D): cols >= D are real in-bounds pad rows (never
    # an "other"), so the only masked-out lane is the d >= D pad col -> 0.
    dmask = (offs_d < D)[None, :]

    src = b * D * h + q * c_in + r * h + offs_h[None, :] + offs_d[:, None] * h
    x = tl.load(X + src, mask=dmask, other=0.0)
    y = tl.ceil(x)

    dst = b * c_out * h + c * h + offs_h[None, :] + offs_d[:, None] * h
    tl.store(Y + dst, y, mask=dmask)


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

        HTILE = 32
        DTILE = 32
        grid = (b, c_out, (h + HTILE - 1) // HTILE, (D + DTILE - 1) // DTILE)
        _ceil_split_cat_kernel[grid](
            x, out,
            c_in, c_out,
            S, h, D,
            HTILE=HTILE,
            DTILE=DTILE,
        )
        return out
