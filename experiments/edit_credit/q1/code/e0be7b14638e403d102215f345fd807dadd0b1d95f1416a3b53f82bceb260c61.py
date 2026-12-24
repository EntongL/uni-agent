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
    F,
    FP,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    p = tl.program_id(1)
    npg = tl.num_programs(1)

    base = b * F * HW
    offs_f = tl.arange(0, FP)
    for col0 in range(p * BLOCK, HW, npg * BLOCK):
        offs_c = col0 + tl.arange(0, BLOCK)
        cmask = offs_c < HW
        fmask = offs_f < F

        # vals[FP, BLOCK]: padded lane f<F holds X[(b*F + f)*HW + col], f>=F -> -inf
        ptrs = base + offs_f[:, None] * HW + offs_c[None, :]
        valid = (fmask[:, None] & cmask[None, :])
        raw = tl.load(X + ptrs, mask=valid, other=0.0)
        vals = tl.where(fmask[:, None], raw, float('-inf'))

        # rank_fj = sum_f' (val_f'j < val_fj) + ((val_f'j == val_fj) & (f' < f))
        v_i = vals[:, :, None]
        v_j = vals[:, None, :]
        f_i = offs_f[:, None]
        f_j = offs_f[None, :]
        less = tl.sum(tl.where(v_i < v_j, 1, 0), axis=0)
        eq_before = tl.sum(tl.where((v_i == v_j) & (f_i < f_j), 1, 0), axis=0)
        ranks = less + eq_before  # [FP, BLOCK]

        # scatter: out[(b*F + rank_fj)*HW + col_j] = f ; only real lanes f<F
        out_pos = (base + (offs_f[:, None] + ranks) * HW + offs_c[None, :])
        omask = fmask[:, None] & cmask[None, :]
        tl.store(OUT + out_pos, offs_f.to(tl.int64)[:, None], mask=omask)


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
        FP = 4
        NCOLS = (HW + BLOCK - 1) // BLOCK
        grid = (B, NCOLS)
        _argsort_flatten_kernel[grid](
            x, out, B, HW, F, FP, BLOCK=BLOCK,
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
