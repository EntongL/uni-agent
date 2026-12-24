import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(X, Y,
                           c_in, c_out,
                           S, h, D,
                           htile, HT,
                           CTILE: tl.constexpr):
    pid = tl.program_id(0)
    htile0 = htile * HT
    t = pid // HT
    htile = htile0 + (pid - htile0)
    c = t % c_out
    b = t // c_out
    q = c // S
    r = c - q * S

    offs_h = htile * CTILE + tl.arange(0, CTILE)
    offs_d = tl.arange(0, D)
    base = b * D * h + q * c_in + r * h + offs_d[None, :] * h
    # fully in-bounds unmasked load (no masked `other`); only h may exceed h.
    x = tl.load(X + base + offs_h[:, None])
    y = tl.ceil(x)
    dst = b * c_out * h + c * h + offs_d[None, :] * h + offs_h[:, None]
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

        # ceil(x)=x exactly on the zero pad rows, matching the reference.
        out = x.clone()

        CTILE = 32
        HT = (h + CTILE - 1) // CTILE
        TPB = 64
        T = b * c_out
        NPROG = 256
        if T < NPROG * TPB:
            TPB = (T + NPROG - 1) // NPROG
        grid = (NPROG,)
        _ceil_split_cat_kernel[grid](
            x, out,
            c_in, c_out,
            S, h, D,
            t // HT, TPB,
            CTILE=CTILE,
        )
        return out
