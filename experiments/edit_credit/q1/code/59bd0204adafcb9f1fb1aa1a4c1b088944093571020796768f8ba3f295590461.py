import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    X, OUT,
    B: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    ph: tl.constexpr, pw: tl.constexpr, nH: tl.constexpr, nW: tl.constexpr, L: tl.constexpr,
    MID: tl.constexpr, LT: tl.constexpr, NL: tl.constexpr,
    EPS,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    CHW: tl.constexpr = C * H * W
    HW: tl.constexpr = H * W

    i_off = tl.arange(0, ph)
    col_off = tl.arange(0, W)
    acc = tl.zeros((ph, pw), dtype=X.dtype.element_ty)
    for r in tl.range(nH):
        # rows r*ph + i for i in [0,ph); cols all W
        # flat offset = (b*C + c)*HW + (r*ph + i)*W + col
        base = (b * C + c) * HW + (r * ph) * W
        ptrs = X + base + i_off[:, None] * W + col_off[None, :]
        blk = tl.load(ptrs)  # (ph, W)
        sq = blk * blk
        sq3 = tl.reshape(sq, (ph, nW, pw))
        s_ij = tl.sum(sq3, axis=1)  # (ph, pw)
        acc += s_ij

    scale = tl.rsqrt(acc + EPS)  # (ph, pw)
    store_v = tl.reshape(scale, (ph * pw,))  # (ph*pw,)
    m2 = tl.arange(0, ph * pw)
    base_out = b * (MID * L) + (c * (ph * pw)) * L

    lt_off = tl.arange(0, LT)
    for lc in tl.range(NL):
        l0 = lc * LT
        ptrs_o = OUT + base_out + m2[:, None] * L + (l0 + lt_off)[None, :]
        val_mat = tl.broadcast_to(store_v[:, None], (ph * pw, LT))
        tl.store(ptrs_o, val_mat)


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        ph, pw = self.patch_size
        B, C, H, W = x.shape
        nH = H // ph
        nW = W // pw
        L = nH * nW
        MID = C * ph * pw
        EPS = 1e-8
        LT = 128
        NL = triton.cdiv(L, LT)

        x = x.contiguous()
        out = torch.empty((B, MID, L), device=x.device, dtype=x.dtype)

        grid = (B * C,)
        _unfold_rsqrt_kernel[grid](
            x, out,
            B, C, H, W,
            ph, pw, nH, nW, L,
            MID, LT, NL,
            EPS,
        )
        return out
