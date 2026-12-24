import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        B, C, H, W,
                        PT, PL, PB, PR,
                        MINV, MAXV, PADV):
    # program_id(0) indexes (c, r, oc) over C*H*(W+2); b is a compile-time
    # python-int loop (B is a python int at launch). All arithmetic is scalar.
    oc = tl.program_id(0) % (W + 2)
    t = tl.program_id(0) // (W + 2)
    r = t % H
    c = t // H

    OH = H + 2
    OW = W + 2

    # source column within image, -1 when oc is a pad column
    src_col = oc - PL
    # source row within image, -1 when oc-row is a pad row
    src_row = r - PT

    in_bounds = (src_col >= 0) & (src_col < W) & (src_row >= 0) & (src_row < H)

    out_base = c * (OH * OW) + r * OW + oc
    x_base = c * (H * W) + r * W + oc - PL

    for b in range(B):
        if in_bounds:
            xv = tl.load(X + b * (C * H * W) + x_base)
            xv = tl.maximum(xv, MINV)
            xv = tl.minimum(xv, MAXV)
            tl.store(OUT + b * (C * OH * OW) + out_base, xv)
        else:
            tl.store(OUT + b * (C * OH * OW) + out_base, PADV)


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
        nprog = C * H * OW
        if nprog > 0:
            _clamp_pad2d_kernel[(nprog,)](
                x, out, B, C, H, W, pt, pl, pb, pr,
                self.min_val, self.max_val, self.padding_value,
            )
        return out
