import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        B, C, H, W,
                        PT, PL, PB, PR,
                        MINV, MAXV, PADV,
                        NP, NS):
    total = B * C * H * W
    stride_b = C * H * W
    stride_c = H * W
    ostride = W + 2
    rstride = (W + 2) * (H + 2)
    cstride = (W + 2) * (H + 2) * C

    pid = tl.program_id(0)
    for n in tl.range(pid, total, NP):
        o = n % W
        r = (n // W) % H
        c = (n // (W * H)) % C
        b = n // (W * H * C)

        x = tl.load(X + b * stride_b + c * stride_c + r * W + o)
        x = tl.maximum(x, MINV)
        x = tl.minimum(x, MAXV)

        obase = b * cstride + c * rstride
        tl.store(OUT + obase + (r + PT) * ostride + (o + PL), x)
        tl.store(OUT + obase + PT * ostride + (o + PL), PADV)
        tl.store(OUT + obase + (H + PT) * ostride + (o + PL), PADV)
        tl.store(OUT + obase + (r + PT) * ostride + PL, PADV)
        tl.store(OUT + obase + (r + PT) * ostride + (W + PL), PADV)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pt, pl, pb, pr = self.pad_size
        OH = H + pt + pb
        OW = W + pl + pr
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        total = B * C * H * W
        if total > 0:
            NP = 256
            _clamp_pad2d_kernel[(NP,)](
                x, out, B, C, H, W, pt, pl, pb, pr,
                self.min_val, self.max_val, self.padding_value,
                NP, NP,
            )
        return out
