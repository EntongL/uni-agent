import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_avgpool1d_kernel(
    X_ptr, Y_ptr,
    B, C, L,
    K, S, P,
    C_out,
    BLOCK_L: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    X has shape (B, C, L) contiguous.
    We compute:
      x_t = transpose(X, 1, 2)  -> shape (B, L, C)
      pooled = AvgPool1d(K, S, P)(x_t)  -> operates on last dim (size C), output (B, L, C_out)
      Y = transpose(pooled, 1, 2)  -> shape (B, C_out, L)

    Y[b, co, l] = (1/K) * sum_{dp=0}^{K-1} X[b, co*S - P + dp, l]  (with 0 for out-of-bounds c)
    """
    pid_co = tl.program_id(0)  # over C_out
    pid_b = tl.program_id(1)   # over B
    pid_l_block = tl.program_id(2)  # over L in blocks

    l_start = pid_l_block * BLOCK_L
    l_offsets = l_start + tl.arange(0, BLOCK_L)
    l_mask = l_offsets < L

    # dp offsets: 0, 1, ..., K-1 (padded to BLOCK_K)
    dp_offsets = tl.arange(0, BLOCK_K)
    dp_mask = dp_offsets < K

    # source channel for each dp: src_c = pid_co * S - P + dp
    src_c = pid_co * S - P + dp_offsets  # shape (BLOCK_K,)
    c_valid = (src_c >= 0) & (src_c < C) & dp_mask  # shape (BLOCK_K,)

    # We need to load X[b, src_c[dp], l] for all valid dp
    # X pointer offset: b * C * L + src_c * L + l
    # Shape: (BLOCK_K, BLOCK_L)
    # src_c_safe: clamp to [0, C-1] for safe pointer arithmetic
    src_c_safe = tl.where(c_valid, src_c, 0)  # shape (BLOCK_K,)

    # Build 2D indices: (BLOCK_K, BLOCK_L)
    # x_idx[dp, l] = b * C * L + src_c_safe[dp] * L + l_offsets[l]
    x_offsets = pid_b * C * L + src_c_safe[:, None] * L + l_offsets[None, :]
    load_mask = c_valid[:, None] & l_mask[None, :]

    x_vals = tl.load(X_ptr + x_offsets, mask=load_mask, other=0.0)  # (BLOCK_K, BLOCK_L)

    # Sum over dp dimension (axis 0)
    acc = tl.sum(x_vals, axis=0)  # (BLOCK_L,)

    # count_include_padding=True: divisor is always K
    acc = acc / K.to(acc.dtype)

    # Store to Y[b, pid_co, l]
    # Y shape: (B, C_out, L), contiguous
    y_offsets = pid_b * C_out * L + pid_co * L + l_offsets
    tl.store(Y_ptr + y_offsets, acc, mask=l_mask)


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

        # After transpose(1,2): shape (B, L, C)
        # AvgPool1d on last dim (size C) with kernel K, stride S, padding P
        C_padded = C + 2 * P
        C_out = (C_padded - K) // S + 1

        # Output shape: (B, C_out, L)
        y = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)

        BLOCK_L = min(triton.next_power_of_2(L), 256)
        BLOCK_K = triton.next_power_of_2(K)

        num_l_blocks = triton.cdiv(L, BLOCK_L)

        grid = (C_out, B, num_l_blocks)
        _transpose_avgpool1d_kernel[grid](
            x, y,
            B, C, L,
            K, S, P,
            C_out,
            BLOCK_L=BLOCK_L,
            BLOCK_K=BLOCK_K,
        )
        return y
