import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_fused_kernel(x_ptr, out_ptr, g_ptr, b_ptr, ln_w_ptr, ln_b_ptr,
                        H, HW, eps, AFFINE, LN_AFFINE, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # one program per (n, c) pair
    n = pid // 3
    c = pid % 3

    base = x_ptr + (n * 3 + c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    # ---- Pass 1: gather over (H, W) ----
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for h in range(H):
        vals = tl.load(base + h * HW + offs, mask=mask)
        acc += vals
    mean1 = tl.sum(acc) / HW
    var1 = tl.sum(acc * acc) / HW - mean1 * mean1

    # ---- Pass 2: normalize (GroupNorm) then accumulate LN stats ----
    inv_std1 = 1.0 / tl.sqrt(var1 + eps)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    acc2sq = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for h in range(H):
        vals = tl.load(base + h * HW + offs, mask=mask)
        xn = (vals - mean1) * inv_std1
        if AFFINE:
            gamma = tl.load(g_ptr + c)
            beta = tl.load(b_ptr + c)
            xn = xn * gamma + beta
        acc2 += xn
        acc2sq += xn * xn
    mean2 = tl.sum(acc2) / HW
    var2 = tl.sum(acc2sq) / HW - mean2 * mean2
    inv_std2 = 1.0 / tl.sqrt(var2 + eps)

    # ---- Pass 3: normalize (LayerNorm) + optional LN affine, store ----
    out_base = out_ptr + (n * 3 + c) * HW
    for h in range(H):
        vals = tl.load(base + h * HW + offs, mask=mask)
        xn = (vals - mean1) * inv_std1
        if AFFINE:
            gamma = tl.load(g_ptr + c)
            beta = tl.load(b_ptr + c)
            xn = xn * gamma + beta
        y = (xn - mean2) * inv_std2
        if LN_AFFINE:
            lw = tl.load(ln_w_ptr + offs, mask=mask)
            lb = tl.load(ln_b_ptr + offs, mask=mask)
            y = y * lw + lb
        tl.store(out_base + h * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.affine = affine

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = max(16, triton.next_power_of_2(HW))
        out = torch.empty_like(x)
        grid = (N * C,)
        _gn_ln_fused_kernel[grid](
            x, out,
            self.group_norm.weight, self.group_norm.bias,
            self.layer_norm.weight, self.layer_norm.bias,
            H, HW, self.group_norm.eps,
            self.affine, True,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
