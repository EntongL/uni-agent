import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_avgpool1d_fused(
    X_ptr, Y_ptr,
    B, C, L,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
    C_out: tl.constexpr,
    BL_b: tl.constexpr, BL_l: tl.constexpr,
):
    """
    Fused transpose + AvgPool1d + transpose kernel.

    X: (B, C, L) input, contiguous
    Y: (B, C_out, L) output, contiguous

    Y[b, co, l] = (1/K) * sum_{dp=0}^{K-1} X[b, co*S+dp-P, l]  (0 if idx out of [0,C))

    Grid: (cdiv(B, BL_b), cdiv(L, BL_l))
    """
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)

    b_offs = pid_b * BL_b + tl.arange(0, BL_b)
    l_offs = pid_l * BL_l + tl.arange(0, BL_l)
    b_mask = b_offs < B
    l_mask = l_offs < L
    bl_mask = b_mask[:, None] & l_mask[None, :]  # (BL_b, BL_l)

    # Loop over output channels (C_out is small, constexpr)
    for co in tl.range(0, C_out):
        acc = tl.zeros((BL_b, BL_l), dtype=X_ptr.dtype.element_ty)
        for dp in tl.range(0, K):
            src_c = co * S + dp - P
            # src_c is a compile-time scalar since co, dp, S, P are all constexpr-derived
            # Use tl.where for safety with runtime C comparison
            valid = (src_c >= 0) & (src_c < C)
            safe_c = tl.where(valid, src_c, 0)
            ptrs = X_ptr + b_offs[:, None] * (C * L) + safe_c * L + l_offs[None, :]
            vals = tl.load(ptrs, mask=bl_mask & valid, other=0.0)
            acc += vals
        acc = acc / K
        y_ptrs = Y_ptr + b_offs[:, None] * (C_out * L) + co * L + l_offs[None, :]
        tl.store(y_ptrs, acc, mask=bl_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding

        C_padded = C + 2 * P
        C_out = (C_padded - K) // S + 1

        y = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)

        BL_b = triton.next_power_of_2(B)
        BL_l = triton.next_power_of_2(L)

        grid = (triton.cdiv(B, BL_b), triton.cdiv(L, BL_l))
        _transpose_avgpool1d_fused[grid](
            x, y,
            B, C, L,
            K=K, S=S, P=P,
            C_out=C_out,
            BL_b=BL_b, BL_l=BL_l,
        )
        return y
