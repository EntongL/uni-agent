import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_avgpool1d_2d_kernel(
    X_ptr,  # input (B, C_in, L) contiguous
    Out_ptr,  # output (B, L_out, L) contiguous
    B, C_in, L,
    L_out,
    KS: tl.constexpr,  # kernel_size
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,  # power of 2 >= C_in
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C_in

    # Load X[b, :, l_block] as a [BLOCK_C, BLOCK_L] tile
    # X is (B, C_in, L), so X[b, c, l] is at X_ptr + b*C_in*L + c*L + l
    x_tile = tl.load(X_ptr + pid_b * C_in * L + c_offs[:, None] * L + l_offs[None, :],
                     mask=c_mask[:, None] & l_mask[None, :], other=0.0)
    # x_tile shape: [BLOCK_C, BLOCK_L]

    out_base = Out_ptr + pid_b * L_out * L

    for m in tl.range(0, L_out):
        c_start = m * STRIDE - PAD
        # For each c in [0, BLOCK_C), check if c is in the valid window for output m
        # Window for m: [c_start, c_start + KS)
        # c is valid if: c_start <= c < c_start + KS AND 0 <= c < C_in
        in_window = (c_offs >= c_start) & (c_offs < c_start + KS) & c_mask
        # in_window shape: [BLOCK_C]
        # Extend to [BLOCK_C, BLOCK_L]
        in_window_2d = in_window[:, None] & l_mask[None, :]

        # Sum over c dimension where in_window
        masked_x = tl.where(in_window_2d, x_tile, 0.0)
        # Count valid elements per l position
        cnt_2d = tl.where(in_window_2d, 1.0, 0.0).to(x_tile.dtype)
        # Sum along axis 0 (c dimension)
        acc = tl.sum(masked_x, axis=0)  # [BLOCK_L]
        cnt = tl.sum(cnt_2d, axis=0)    # [BLOCK_L]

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
        BLOCK_C = triton.next_power_of_2(C_in)
        grid = (B, triton.cdiv(L, BLOCK_L))

        _transpose_avgpool1d_2d_kernel[grid](
            x, out,
            B, C_in, L,
            L_out,
            KS=self.kernel_size,
            STRIDE=self.stride,
            PAD=self.padding,
            BLOCK_L=BLOCK_L,
            BLOCK_C=BLOCK_C,
        )
        return out
