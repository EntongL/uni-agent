import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    X, OUT,
    B, C, H, W,
    ph, pw, nH, nW, L,
    MID,  # C * ph * pw
    EPS,
):
    # each program handles one (b, c)
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    # S[b,c,i,j] = sum over r in [0,nH), wp in [0,nW) of x[b,c, i+r*ph, j+wp*pw]^2
    acc = tl.zeros((ph, pw), dtype=X.dtype.element_ty)

    for r in range(nH):
        row_base = b * (C * H * W) + c * (H * W) + (r * ph) * W
        i_off = tl.arange(0, ph)
        col_off = tl.arange(0, W)
        blk = tl.load(X + row_base + i_off[:, None] * W + col_off[None, :])
        sq = blk * blk
        sq3 = tl.reshape(sq, (ph, nW, pw))
        s_ij = tl.sum(sq3, axis=1)  # (ph, pw)
        acc += s_ij

    scale = tl.rsqrt(acc + EPS)  # (ph, pw)

    base_out = b * (MID * L) + (c * (ph * pw)) * L
    i_off = tl.arange(0, ph)
    j_off = tl.arange(0, pw)
    l_off = tl.arange(0, L)
    m_off = i_off[:, None] * pw + j_off[None, :]  # (ph, pw)
    store_m = tl.reshape(m_off, (ph * pw,))
    store_v = tl.reshape(scale, (ph * pw,))
    m2 = tl.arange(0, ph * pw)
    val_mat = tl.broadcast_to(store_v[:, None], (ph * pw, L))
    ptrs = OUT + base_out + m2[:, None] * L + l_off[None, :]
    tl.store(ptrs, val_mat)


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

        x = x.contiguous()
        out = torch.empty((B, MID, L), device=x.device, dtype=x.dtype)

        grid = (B * C,)
        _unfold_rsqrt_kernel[grid](
            x, out,
            B, C, H, W,
            ph, pw, nH, nW, L,
            MID,
            EPS,
        )
        return out
