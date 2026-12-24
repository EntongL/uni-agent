import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_transpose_kernel(
    X_ptr, OUT_ptr,
    B, C, L, O,
    KERNEL_SIZE, STRIDE_P, PADDING,
    x_sb, x_sc, x_sl,
    o_sb, o_so, o_sl,
    BLOCK_C: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // L
    l = pid % L

    c_idx = tl.arange(0, BLOCK_C)
    o_idx = tl.arange(0, BLOCK_O)

    # load x[b, c, l] for all c -> shape (BLOCK_C,)
    c_mask = c_idx < C
    x_vals = tl.load(X_ptr + b * x_sb + c_idx * x_sc + l * x_sl, mask=c_mask, other=0.0)

    # 2D: (BLOCK_O, BLOCK_C)
    o_e = o_idx[:, None]  # (BLOCK_O, 1)
    c_e = c_idx[None, :]  # (1, BLOCK_C)

    # win_start in original space for output o: o*STRIDE - PADDING
    win_start = o_e * STRIDE_P - PADDING  # (BLOCK_O, 1)
    # c is in window if: win_start <= c < win_start + KERNEL_SIZE
    in_win = (c_e >= win_start) & (c_e < win_start + KERNEL_SIZE)  # (BLOCK_O, BLOCK_C)
    valid_c = (c_e < C) & (c_e >= 0)  # (1, BLOCK_C)
    valid_o = o_e < O  # (BLOCK_O, 1)
    m2d = in_win & valid_c & valid_o  # (BLOCK_O, BLOCK_C)

    # sum over c for each o (padded positions contribute 0)
    x_bcast = x_vals[None, :]  # (1, BLOCK_C)
    numer = tl.sum(tl.where(m2d, x_bcast, 0.0), axis=1)  # (BLOCK_O,)

    # count_include_pad=True: denominator is always KERNEL_SIZE
    result = numer / KERNEL_SIZE  # (BLOCK_O,)

    # store out[b, o, l]
    o_mask_st = o_idx < O
    tl.store(OUT_ptr + b * o_sb + o_idx * o_so + l * o_sl, result, mask=o_mask_st)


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
        O = (C + 2 * P - K) // S + 1

        x = x.contiguous()
        out = torch.empty((B, O, L), device=x.device, dtype=x.dtype)

        BLOCK_C = max(triton.next_power_of_2(C), 2)
        BLOCK_O = max(triton.next_power_of_2(O), 2)

        grid = (B * L,)
        _avgpool_transpose_kernel[grid](
            x, out,
            B, C, L, O,
            K, S, P,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_C=BLOCK_C,
            BLOCK_O=BLOCK_O,
        )
        return out
