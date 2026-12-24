import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(X, Y,
                           c_in, c_out,
                           S, h, D,
                           B, T, C,
                           TPB: tl.constexpr):
    pid = tl.program_id(0)
    t0 = pid * TPB
    t1 = t0 + TPB

    for t in range(t0, t1):
        # t -> (b, c, d, hh) row-major over [B, c_out, D, h]
        hh = t % h
        t = t // h
        d = t % D
        t = t // D
        c = t % C
        b = t // C
        q = c // S
        r = c - q * S
        xin = b * D * h + q * c_in + r * h + d * h + hh
        m = (d < D) & (hh < h)
        xv = tl.load(X + xin, mask=m, other=0.0)
        yv = tl.ceil(xv)
        dst = b * c_out * h + c * h + d * h + hh
        tl.store(Y + dst, yv, mask=m)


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
        B = x.shape[0]
        h = x.shape[-1]
        D = x.shape[d + 1] if (d + 1) < nd else 1
        c_in = x.shape[d]
        C = c_in // S * S

        out = torch.zeros(x.shape, dtype=x.dtype, device=x.device)

        TPB = 1024
        T = B * C * D * h
        NPROG = 256
        if T < NPROG * TPB:
            TPB = (T + NPROG - 1) // NPROG
        grid = (NPROG,)
        _ceil_split_cat_kernel[grid](
            x, out,
            c_in, C,
            S, h, D,
            B, T, C,
            TPB=TPB,
        )
        return out
