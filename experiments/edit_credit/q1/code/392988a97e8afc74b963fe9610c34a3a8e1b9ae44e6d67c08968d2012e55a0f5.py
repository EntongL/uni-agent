import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flatten_kernel(
    X,
    OUT,
    height,
    width,
    F: tl.constexpr,
):
    row = tl.program_id(0)   # batch b
    col = tl.program_id(1)   # hw_idx = h*width + w

    offs_f = tl.arange(0, F)
    # vals[f] = X[b, f, hw_idx] = X[(b*F + f)*height*width + col]
    vals = tl.load(X + (row * F + offs_f) * height * width + col)

    # rank of each feature among the F values (ascending, stable)
    # rank_f = sum_g (val_g < val_f) + sum_g ((val_g == val_f) & (g < f))
    ranks = tl.zeros((F,), dtype=tl.int32)
    for f in tl.static_range(F):
        vf = tl.sum(tl.where(offs_f == f, vals, 0.0))
        less = tl.sum(tl.where(vals < vf, 1, 0))
        eq_before = tl.sum(tl.where((vals == vf) & (offs_f < f), 1, 0))
        ranks = tl.where(offs_f == f, less + eq_before, ranks)

    # out flat position: (row*F + rank_f) * height * width + col
    out_pos = (row * F + ranks) * height * width + col
    tl.store(OUT + out_pos, offs_f.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, F, H, W = x.shape
        assert self.dim == 1
        out = torch.empty((B * F, H * W), device=x.device, dtype=torch.int64)
        grid = (B, H * W)
        _argsort_flatten_kernel[grid](
            x, out, H, W, F=F,
        )
        return out


def get_inputs():
    batch_size = 16
    num_features = 3
    height = 256
    width = 256
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [1]
