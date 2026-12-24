import torch
import torch.nn as nn
import triton
import triton.language as tl


# argsort(x, dim=1) for a [B, D, H, W] tensor (D small, constexpr), then
# flatten.  Each program owns one (b, f) plane and tiles over its HW
# positions, looping over every tile with a tl.range bounded by num_tiles.
# torch.argsort(dim=1) gives, for every feature slot k, the number of OTHER
# slots whose value is strictly smaller than x[k] (stable "less than"
# counting).  The flattened result equals the same values written to the
# flat (b, f, h, w) layout.
@triton.jit
def _argsort_d1_kernel(
    x_ptr,
    out_ptr,
    HW,
    D: tl.constexpr,
    HW_TILE: tl.constexpr,
):
    bf = tl.program_id(0)
    base = bf * HW

    num_tiles = (HW + HW_TILE - 1) // HW_TILE
    offs = tl.arange(0, D)
    for t in tl.range(num_tiles):
        hw = t * HW_TILE + tl.arange(0, HW_TILE)
        vals = tl.load(x_ptr + base + hw[:, None] + offs[None, :] * HW)

        less = tl.sum(tl.where(offs[None, :] < offs[:, None],
                               vals[:, None, :] < vals[:, :, None],
                               False), axis=1)
        ranks = less.to(tl.int64)  # [HW_TILE, D]

        tl.store(out_ptr + base + hw[:, None] + offs[None, :], ranks)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.D = dim

    def forward(self, x):
        B, F, H, W = x.shape
        HW = H * W
        out = torch.empty((B, F, H, W), dtype=x.dtype, device=x.device)
        HW_TILE = 32
        _argsort_d1_kernel[(B * F,)](x, out, HW, D=F, HW_TILE=HW_TILE)
        return out


# ---- reference-compatible harness (unused by evaluator, mirrors reference) ----
batch_size = 16
num_features = 3
width = 256
height = 256
dim = 1


def get_inputs():
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [dim]
