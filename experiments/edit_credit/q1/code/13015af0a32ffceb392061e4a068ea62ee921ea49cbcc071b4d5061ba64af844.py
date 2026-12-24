import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.cos(nn.ConstantPad1d(padding_size, padding_value)(x)) on a 2-D [B, W]
# input -> [B, M] (M = W + PL + PR) row-major output.
#
# The pad value is delivered to the pad columns by the masked load itself
# (other=PV), so the stored value is always a fully-populated float: a real
# column carries its input value, a pad column carries PV.  The source index is
# clamped into [0, W-1] so the masked-out (pad) read is provably in-bounds and
# only its masked `other=PV` value is ever used.  cos then runs on that value.
@triton.jit
def _cos_pad_kernel(X, OUT, W, M, PL, PR, PV):
    row = tl.program_id(0)
    c = tl.program_id(1)                 # c in [0, M)
    is_pad = (c < PL) | (c >= (W + PL))  # True on left/right pad columns
    src = c - PL                         # real input column (>= W+PL-PR on right pad)
    s = tl.maximum(0, tl.minimum(src, W - 1))  # clamp -> always in [0, W-1]
    v = tl.load(X + row * W + s, mask=is_pad, other=PV)
    # is_pad -> PV ; real column -> its input value (src in [0, W-1])
    tl.store(OUT + row * M + c, tl.cos(v))


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pl = int(padding_size[0])
        self.pr = int(padding_size[1])
        self.pv = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, W = x.shape
        M = W + self.pl + self.pr
        out = torch.empty((B, M), device=x.device, dtype=x.dtype)
        grid = (B, M)
        _cos_pad_kernel[grid](x, out, W, M, self.pl, self.pr, self.pv)
        return out
