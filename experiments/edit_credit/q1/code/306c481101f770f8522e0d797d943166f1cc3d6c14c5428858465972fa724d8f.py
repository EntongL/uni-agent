import torch
import triton
import triton.language as tl


# torch.cos(nn.ConstantPad1d(padding_size, padding_value)(x)) on a 2-D [B, W]
# input -> [B, M] (M = W + PL + PR) row-major output, all in one Triton kernel.
#
# Every element is written exactly once.  For each output column c the source
# input column is src = c - PL; a column is "inside" iff 0 <= src < W.  The
# source index is clamped to [0, W-1] so the (masked) read is always in-bounds,
# and the loaded value is selected with tl.where: real columns take the loaded
# input value, pad columns take the runtime pad value PV.  cos runs on that
# selected value.  The masked load carries a literal other=0.0 (its masked
# value is never used for real columns), and PV enters only through the
# tl.where selection -- which is the form this NPU backend lowers correctly.
@triton.jit
def _pad1d_cos_kernel(X, OUT, W, M, PL, PR, PV):
    b = tl.program_id(0)
    c = tl.program_id(1)                       # c in [0, M)
    src = c - PL                               # real input column index
    inside = (src >= 0) & (src < W)
    s = tl.maximum(0, tl.minimum(src, W - 1))  # clamp -> in-bounds [0, W-1]
    val = tl.load(X + b * W + s, mask=inside, other=0.0)
    xval = tl.where(inside, val, PV)
    tl.store(OUT + b * M + c, tl.cos(xval))


class ModelNew(torch.nn.Module):
    def __init__(self, padding_size, padding_value):
        self.pl = int(padding_size[0])
        self.pr = int(padding_size[1])
        self.pv = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, W = x.shape
        M = W + self.pl + self.pr
        out = torch.empty((B, M), dtype=x.dtype, device=x.device)
        grid = (B, M)
        _pad1d_cos_kernel[grid](x, out, W, M, self.pl, self.pr, self.pv)
        return out
