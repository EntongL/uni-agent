import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_avgpool1d_kernel(
    X_ptr,  # input (B, C_in, L) contiguous
    Out_ptr,  # output (B, L_out, L) contiguous
    B, C_in, L,
    L_out,
    KS: tl.constexpr,  # kernel_size
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
    KC: tl.constexpr,  # number of valid k contributions (compile-time unrolled)
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L

    x_base = X_ptr + pid_b * C_in * L
    out_base = Out_ptr + pid_b * L_out * L

    for m in tl.range(0, L_out):
        c_base = m * STRIDE - PAD

        # Unroll over kernel_size contributions using constexpr range
        # For each k in [0, KS), c_idx = c_base + k
        # We need to handle bounds checking at runtime since c_base varies with m
        # Use a different approach: load with clamped indices and mask

        # Since KS is small (3), let's handle each k explicitly via tl.static_range
        acc = tl.zeros([BLOCK_L], dtype=X_ptr.dtype.element_ty)
        cnt = tl.zeros([BLOCK_L], dtype=X_ptr.dtype.element_ty)

        for k in tl.static_range(KS):
            c_idx = c_base + k
            # c_idx is a scalar (runtime value since c_base depends on m)
            # We need to conditionally load
            # Use tl.where for the mask approach:
            # If c_idx is out of bounds, we load 0 and don't add to count
            # But we can't do scalar if easily, so use pointer arithmetic with clamping
            c_clamped = tl.where(c_idx >= 0, c_idx, 0)
            c_clamped = tl.where(c_clamped < C_in, c_clamped, 0)
            valid = (c_idx >= 0) & (c_idx < C_in)

            # Load: x_base + c_clamped * L + l_offs
            x_vals = tl.load(x_base + c_clamped * L + l_offs, mask=l_mask, other=0.0)
            # Mask out invalid contributions
            x_vals = tl.where(valid, x_vals, 0.0)
            acc += x_vals
            cnt += tl.where(valid, 1.0, 0.0)

        out_vals = acc / cnt
        tl.store(out_base + m * L + l_offs, out_vals, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.L_out = (in_channels + 2 * padding - kernel_size) // stride + 1

    def forward(self, x):
        B, C_in, L = x.shape
        L_out = self.L_out

        out = torch.empty((B, L_out, L), device=x.device, dtype=x.dtype)

        BLOCK_L = min(triton.next_power_of_2(L), 128)
        grid = (B, triton.cdiv(L, BLOCK_L))

        _transpose_avgpool1d_kernel[grid](
            x, out,
            B, C_in, L,
            L_out,
            KS=self.kernel_size,
            STRIDE=self.stride,
            PAD=self.padding,
            BLOCK_L=BLOCK_L,
            KC=self.kernel_size,
        )
        return out
