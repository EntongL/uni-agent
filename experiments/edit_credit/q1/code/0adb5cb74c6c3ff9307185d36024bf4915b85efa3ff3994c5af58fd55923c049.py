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
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)

    b = pid_b
    l_base = pid_l * BLOCK_L

    l_idx = l_base + tl.arange(0, BLOCK_L)
    l_mask = l_idx < L

    c_idx = tl.arange(0, BLOCK_C)
    o_idx = tl.arange(0, BLOCK_O)

    # Load tile: x[b, c, l_base:l_base+BLOCK_L] -> shape (BLOCK_C, BLOCK_L)
    c_mask = c_idx < C
    # 2D load: (BLOCK_C, BLOCK_L)
    load_mask = c_mask[:, None] & l_mask[None, :]
    x_tile = tl.load(
        X_ptr + b * x_sb + c_idx[:, None] * x_sc + l_idx[None, :] * x_sl,
        mask=load_mask, other=0.0
    )  # (BLOCK_C, BLOCK_L)

    # For each (o, c) check if c is in pooling window for o
    o_e = o_idx[:, None, None]  # (BLOCK_O, 1, 1)
    c_e = c_idx[None, :, None]  # (1, BLOCK_C, 1)
    l_b = l_idx[None, None, :]  # (1, 1, BLOCK_L)

    win_start = o_e * STRIDE_P - PADDING  # (BLOCK_O, 1, 1)
    in_win = (c_e >= win_start) & (c_e < win_start + KERNEL_SIZE)  # (1, BLOCK_C, 1) broadcast to (BLOCK_O, BLOCK_C, 1)
    valid_c = (c_idx < C)  # (BLOCK_C,)
    valid_o = (o_idx < O)  # (BLOCK_O,)

    # Build 3D mask: (BLOCK_O, BLOCK_C, BLOCK_L)
    m3d = in_win & valid_c[None, :, None] & valid_o[:, None, None] & l_mask[None, None, :]

    # x_tile is (BLOCK_C, BLOCK_L), need to broadcast to (BLOCK_O, BLOCK_C, BLOCK_L)
    x_exp = x_tile[None, :, :]  # (1, BLOCK_C, BLOCK_L) -> broadcast to (BLOCK_O, BLOCK_C, BLOCK_L)

    # Sum over c axis (axis=1)
    numer = tl.sum(tl.where(m3d, x_exp, 0.0), axis=1)  # (BLOCK_O, BLOCK_L)

    # count_include_pad=True: divide by KERNEL_SIZE
    result = numer / KERNEL_SIZE  # (BLOCK_O, BLOCK_L)

    # Store: out[b, o, l]
    store_mask = (o_idx < O)[:, None] & l_mask[None, :]
    tl.store(
        OUT_ptr + b * o_sb + o_idx[:, None] * o_so + l_idx[None, :] * o_sl,
        result,
        mask=store_mask
    )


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

        BLOCK_L = 32
        BLOCK_C = max(triton.next_power_of_2(C), 2)
        BLOCK_O = max(triton.next_power_of_2(O), 2)

        num_l_blocks = triton.cdiv(L, BLOCK_L)
        grid = (B, num_l_blocks)
        _avgpool_transpose_kernel[grid](
            x, out,
            B, C, L, O,
            K, S, P,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_L=BLOCK_L,
            BLOCK_C=BLOCK_C,
            BLOCK_O=BLOCK_O,
        )
        return out
