import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# tanh(x) then softmax over dim=1 (the C axis) for shape [B, C, H, W].
#
# The C axis is the contiguous axis.  A contiguous tile of length T = C*H*W
# holds one whole batch-slice (b0..b_{T-1}, c0, h0, w0) with addresses
# b0*C*H*W + c.  For a given output element the C inputs live at
# base + b*C*H*W + c.  Because T is a multiple of C, a tile's batch indices
# form an arithmetic progression b = first + c*(stride/T); within one tile
# every batch index repeats exactly C times, so a per-tile softmax equals a
# per-batch softmax.
#
# Fixed grid of 256 programs; each loops tiles with tl.num_programs(0).
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_softmax_kernel(X, OUT, B, C, H, W,
                         T: tl.constexpr, stride: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tiles = B * C * H * W // T
    HW = H * W

    for t in tl.range(pid, tiles, nprog):
        off = tl.arange(0, T)
        base = t * T

        # per-element address = base + b*C*H*W + c, with c = off % C
        c = off % C
        # batch index of this tile element (valid only at c==0, guarded below)
        b = (off - c) // (C * H * W)
        # batch index of the element with c==0 in this tile (scalar-ish)
        first = tl.min(b, 0)
        # per-batch index of this element
        q = (off - c) // (H * W)
        # position within the C row (0..C-1), valid only at c==0
        rowc = q % C

        # --- load the C inputs for the (first, rowc) row, scattered into T ---
        addr = base + first * C * H * W + c
        cm = (c == 0)
        v = tl.load(X + addr, mask=cm, other=float("-inf"))
        # tanh via exp
        e2 = tl.exp(2.0 * v)
        v = (e2 - 1.0) / (e2 + 1.0)
        m = tl.max(v, 0)
        e = tl.exp(v - m)
        s = tl.sum(e, 0)
        p = e / s
        # scatter the softmax value of c into its per-element slot
        pv = tl.where((c == 0) & (rowc == c), p, 0.0)

        # --- output address for this element ---
        oaddr = base + b * C * H * W + c
        tl.store(OUT + oaddr, pv)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        T = C * H * W                       # one batch-slice per tile
        stride = B * C * H * W // T         # == B (tiles advance by batch)
        _tanh_softmax_kernel[(256,)](x, out, B, C, H, W, T=T, stride=stride)
        return out
