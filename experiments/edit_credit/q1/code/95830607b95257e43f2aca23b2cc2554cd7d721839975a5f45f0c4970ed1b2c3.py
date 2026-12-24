import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    X_ptr, OUT_ptr,
    B, C, H, W,
    PSH, PSW,
    HP, WP,
    KP,   # C * PSH * PSW
    L,    # HP * WP
    eps,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    # pid_k decodes to (c, py, px): k = c*(PSH*PSW) + py*PSW + px
    PSp2 = PSH * PSW
    c_idx = pid_k // PSp2
    rem = pid_k % PSp2
    py_idx = rem // PSW
    px_idx = rem % PSW

    # We need sum over all l in [0, L) of unfold[b, k, l]^2
    # unfold[b, k, l] where l = pn*WP + po:
    #   = x[b, c_idx, pn*PSH + py_idx, po*PSW + px_idx]
    # So sum over pn in [0,HP), po in [0,WP):
    #   x[b, c_idx, pn*PSH+py_idx, po*PSW+px_idx]^2

    # Accumulate in float32
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)

    # Loop over l in tiles of BLOCK_L
    # l = pn*WP + po, pn in [0,HP), po in [0,WP)
    # We iterate l linearly and decode pn, po
    offs_l = tl.arange(0, BLOCK_L)
    for l_start in range(0, L, BLOCK_L):
        l_idx = l_start + offs_l
        pn = l_idx // WP
        po = l_idx % WP
        row = pn * PSH + py_idx
        col = po * PSW + px_idx
        addr = (pid_b * C + c_idx) * (H * W) + row * W + col
        mask = l_idx < L
        vals = tl.load(X_ptr + addr, mask=mask, other=0.0)
        v32 = vals.to(tl.float32)
        acc += v32 * v32

    total_ss = tl.sum(acc, axis=0)
    rsqrt_val = tl.rsqrt(total_ss + eps)

    # Store to OUT[b, k, 0], shape (B, KP, 1)
    out_addr = (pid_b * KP + pid_k) * 1 + 0
    tl.store(OUT_ptr + out_addr, rsqrt_val.to(OUT_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        B, C, H, W = x.shape
        PSH, PSW = self.patch_size
        HP = H // PSH
        WP = W // PSW
        KP = C * PSH * PSW
        L = HP * WP

        out = torch.empty((B, KP, 1), device=x.device, dtype=x.dtype)

        BLOCK_L = triton.next_power_of_2(L)
        # Cap block size to avoid huge registers; loop handles it
        if BLOCK_L > 1024:
            BLOCK_L = 1024

        grid = (B, KP)
        _unfold_rsqrt_kernel[grid](
            x, out,
            B, C, H, W,
            PSH, PSW,
            HP, WP,
            KP,
            L,
            1e-8,
            BLOCK_L,
        )
        return out
