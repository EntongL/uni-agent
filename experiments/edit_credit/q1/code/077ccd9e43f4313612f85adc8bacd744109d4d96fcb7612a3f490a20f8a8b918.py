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
    hmask = (offs_h < h)[:, None]
    dmask = (offs_d < D)[None, :]
    m = hmask & dmask

    # UNMASKED load: cols < D are always real rows (D>=h), and cols >= D are
    # real in-bounds pad rows of the same b, so every lane address is in-bounds.
    src = b * D * h + q * c_in + r * h + offs_d[None, :] * h + offs_h[:, None]
    x = tl.load(X + src)
    y = tl.ceil(x)

    # MASKED store: only write valid (h,d) cells; masked-out h lanes (>=h) are
    # exactly the zero pad the reference keeps (ceil(0)=0).
    dst = b * c_out * h + c * h + offs_d[None, :] * h + offs_h[:, None]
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
