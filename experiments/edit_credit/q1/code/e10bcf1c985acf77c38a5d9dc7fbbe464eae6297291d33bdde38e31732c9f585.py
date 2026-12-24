import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flatten_kernel(
    X,
    OUT,
    B,
    HW,
    F: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    p = tl.program_id(1)
    npg = tl.num_programs(1)

    base = b * F * HW
    offs_f = tl.arange(0, F)
    for col0 in range(p * BLOCK, HW, npg * BLOCK):
        offs_c = col0 + tl.arange(0, BLOCK)
        mask = offs_c < HW
        # vals[F, BLOCK]: vals[f, j] = X[(b*F + f)*HW + col0 + j]
        vals = tl.load(X + (base + offs_f[:, None] * HW + offs_c[None, :]),
                       mask=mask[None, :], other=0.0)

        # rank_fj = sum_f (val_fj < val_fj') + ((val_fj == val_fj') & (f < f'))
        less = tl.sum(tl.where(vals[:, :, None] < vals[:, None, :], 1, 0), axis=0)
        eq_before = tl.sum(tl.where((vals[:, :, None] == vals[:, None, :]) &
                                    (offs_f[:, None] < offs_f[None, :]), 1, 0), axis=0)
        ranks = less + eq_before  # [F, BLOCK]

        out_pos = (base + (offs_f[:, None] + ranks) * HW + offs_c[None, :])
        tl.store(OUT + out_pos, offs_f.to(tl.int64)[:, None], mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, F, H, W = x.shape
        assert self.dim == 1
        HW = H * W
        out = torch.empty((B * F, HW), device=x.device, dtype=torch.int64)
        BLOCK = 256
        NCOLS = (HW + BLOCK - 1) // BLOCK
        grid = (B, NCOLS)
        _argsort_flatten_kernel[grid](
            x, out, B, HW, F=F, BLOCK=BLOCK,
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
