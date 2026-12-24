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
    q = c // S
    r = c - q * S

    offs_h = htile * HTILE + tl.arange(0, HTILE)
    offs_d = tl.arange(0, D)
    base = b * D * h + q * c_in + r * h + offs_d[None, :] * h
    # masked transpose-load (h-contiguous, d-major) -> (d, h); ceil in Triton
    x = tl.load(X + base + offs_h[:, None], mask=(offs_h < h)[None, :], other=0.0)
    y = tl.trans(tl.ceil(x))  # (h, d)

    dst = b * c_out * h + c * h + offs_d[None, :] * h + offs_h[:, None]
    # masked contiguous-h store (h-major, d-contiguous)
    tl.store(Y + dst, y, mask=(offs_h < h)[:, None])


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

        # pad rows are never re-purposed by the reference -> keep x (ceil(x)=x)
        out = x.clone()

        HTILE = 32
        grid = (b, c_out, (h + HTILE - 1) // HTILE)
        _ceil_split_cat_kernel[grid](
            x, out,
            c_in, c_out,
            S, h, D,
            HTILE=HTILE,
            DTILE=D,
        )
        return out
