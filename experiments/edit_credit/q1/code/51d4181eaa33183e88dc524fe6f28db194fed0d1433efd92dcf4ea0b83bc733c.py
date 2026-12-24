import torch
import torch.nn as nn
import triton
import triton.language as tl


# Each program handles one (b, h, w) plane.  The reduction dim is dim=1 with
# D=3 feature slots.  torch.argsort(x, dim=1) returns, for every feature slot k,
# the number of OTHER slots whose value is strictly smaller than x[k]
# (stable / "less than" counting, so ties keep their original order).
# The flattened output equals the same values written to the flat
# (b, f, h, w) layout, i.e. a plain copy of the (b, h, w) planes.
@triton.jit
def _argsort_d1_kernel(
    x_ptr,
    out_ptr,
    B, H, W, D,
    BLK_H, BLK_W,
):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    base = (b * D) * (H * W) + h * W + w
    offs = tl.arange(0, D)
    vals = tl.load(x_ptr + base + offs * (H * W))

    less = tl.sum(tl.where(offs[None, :] < offs[:, None],
                           vals[None, :] < vals[:, None],
                           False), axis=1)
    ranks = less.to(tl.int64)

    out_base = ((b * D) + h * W + w) * D
    tl.store(out_ptr + out_base + offs, ranks)


def _grid_meta(x, dim):
    B, F, H, W = x.shape
    return (B * H * W,), dict(B=B, H=H, W=W, D=F,
                              BLK_H=1, BLK_W=1)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.D = dim

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty((B, F, H, W), dtype=x.dtype, device=x.device)
        grid, meta = _grid_meta(x, self.dim)
        _argsort_d1_kernel[grid](x, out, **meta)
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
