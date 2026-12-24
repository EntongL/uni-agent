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
    kernel_size: tl.constexpr,
    stride_val: tl.constexpr,
    padding_val: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L

    # k_offs for kernel dimension (we'll mask out-of-bounds)
    k_offs = tl.arange(0, BLOCK_K)

    for m in tl.range(0, L_out):
        c_base = m * stride_val - padding_val
        # c indices for each k: c_base + k_offs
        c_indices = c_base + k_offs  # shape [BLOCK_K]
        # Valid mask: 0 <= c_indices < C_in and k_offs < kernel_size
        c_valid = (c_indices >= 0) & (c_indices < C_in) & (k_offs < kernel_size)  # shape [BLOCK_K]

        # We need to sum X[b, c_indices[k], l_offs[l]] for valid k
        # X_ptr + b*C_in*L + c*L + l
        # This is a 2D reduction: sum over k dimension
        # Load a [BLOCK_K, BLOCK_L] tile
        # X address for element (k, l): X_ptr + pid_b*C_in*L + c_indices[k]*L + l_offs[l]
        # We can't directly do 2D indexing with different c per row easily in Triton
        # Instead, loop over k (kernel_size is small, typically 3)

        acc = tl.zeros([BLOCK_L], dtype=X_ptr.dtype.element_ty)
        cnt = tl.zeros([BLOCK_L], dtype=X_ptr.dtype.element_ty)

        for k in tl.range(0, kernel_size):
            c_idx = c_base + k
            in_bounds = (c_idx >= 0) & (c_idx < C_in)
            if in_bounds:
                x_vals = tl.load(X_ptr + pid_b * C_in * L + c_idx * L + l_offs, mask=l_mask, other=0.0)
                acc += x_vals
                cnt += 1.0

        out_vals = acc / cnt
        tl.store(Out_ptr + pid_b * L_out * L + m * L + l_offs, out_vals, mask=l_mask)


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
            kernel_size=self.kernel_size,
            stride_val=self.stride,
            padding_val=self.padding,
            BLOCK_L=BLOCK_L,
            BLOCK_K=triton.next_power_of_2(self.kernel_size),
        )
        return out
