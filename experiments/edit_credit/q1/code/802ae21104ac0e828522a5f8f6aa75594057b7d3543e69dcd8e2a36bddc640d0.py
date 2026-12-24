import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        B, C, H, W,
                        PT, PL, PB, PR,
                        MINV, MAXV, PADV,
                        BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    o = n % W
    r = (n // W) % H
    c = (n // (W * H)) % C
    b = n // (W * H * C)

    # in-image region
    x = tl.load(X + ((b * C + c) * H + r) * W + o)
    x = tl.maximum(x, MINV)
    x = tl.minimum(x, MAXV)
    tl.store(OUT + ((b * C + c) * (H + 2) + (r + PT)) * (W + 2) + (o + PL), x)

    # top border row (r_out == PT)
    tl.store(OUT + ((b * C + c) * (H + 2) + PT) * (W + 2) + (o + PL), PADV)
    # bottom border row (r_out == H + PT)
    tl.store(OUT + ((b * C + c) * (H + 2) + (H + PT)) * (W + 2) + (o + PL), PADV)
    # left border col (o_out == PL)
    tl.store(OUT + ((b * C + c) * (H + 2) + (r + PT)) * (W + 2) + PL, PADV)
    # right border col (o_out == W + PL)
    tl.store(OUT + ((b * C + c) * (H + 2) + (r + PT)) * (W + 2) + (W + PL), PADV)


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
            _clamp_pad2d_kernel[(total,)](
                x, out, B, C, H, W, pt, pl, pb, pr,
                self.min_val, self.max_val, self.padding_value,
                BLOCK_SIZE=1,
            )
        return out
