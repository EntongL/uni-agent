import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, K, W, W_out,
    BLOCK_W: tl.constexpr,
    BLOCK_C_OUT: tl.constexpr,
    BLOCK_IM2COL: tl.constexpr,
):
    """Conv1d as GEMM (im2col + dot) + Softmax, for stride=1 padding=0 dilation=1.
    Each program handles one batch element and a tile of BLOCK_W output positions.
    """
    pid_b = tl.program_id(0)
    pid_w_tile = tl.program_id(1)

    w_start = pid_w_tile * BLOCK_W
    w_offsets = tl.arange(0, BLOCK_W)
    w_mask = (w_start + w_offsets) < W_out

    oc_offsets = tl.arange(0, BLOCK_C_OUT)
    oc_mask = oc_offsets < C_out
    im2col_offsets = tl.arange(0, BLOCK_IM2COL)

    # Build im2col tile: shape (BLOCK_IM2COL, BLOCK_W)
    # im2col index j = ic * K + k, where ic = j // K, k = j % K
    # x[b, ic, w_start + w_offsets[i] + k] for stride=1, padding=0, dilation=1
    ic_from_j = im2col_offsets // K
    k_from_j = im2col_offsets % K
    im2col_valid = im2col_offsets < (C_in * K)

    # x pointer base for this batch
    x_base = x_ptr + pid_b * C_in * W

    # Load im2col tile: (BLOCK_IM2COL, BLOCK_W)
    # For im2col row j, col i: x[b, ic_from_j[j], w_start + i + k_from_j[j]]
    # x index: ic * W + (w_start + i + k)
    im2col_row_idx = ic_from_j[:, None] * W  # (BLOCK_IM2COL, 1)
    im2col_col_idx = (w_start + w_offsets[None, :] + k_from_j[:, None])  # (1, BLOCK_W) + (BLOCK_IM2COL, 1)
    # Actually: (BLOCK_IM2COL, BLOCK_W)
    im2col_ptrs = x_base + ic_from_j[:, None] * W + (w_start + k_from_j[:, None] + w_offsets[None, :])
    im2col_mask = im2col_valid[:, None] & w_mask[None, :]
    # Also need to check w_start + k + w_offsets < W
    in_pos = w_start + k_from_j[:, None] + w_offsets[None, :]
    in_bounds = (in_pos < W) & (in_pos >= 0)
    im2col_mask = im2col_mask & in_bounds

    im2col_tile = tl.load(im2col_ptrs, mask=im2col_mask, other=0.0)  # (BLOCK_IM2COL, BLOCK_W)

    # Load weight tile: (BLOCK_C_OUT, BLOCK_IM2COL)
    # weight[oc, ic, k] = w_ptr[oc * C_in * K + ic * K + k] = w_ptr[oc * C_in * K + j]
    # So weight_2d[oc, j] = w_ptr[oc * C_in * K + j]
    w_tile_ptrs = w_ptr + oc_offsets[:, None] * (C_in * K) + im2col_offsets[None, :]
    w_tile_mask = oc_mask[:, None] & im2col_valid[None, :]
    w_tile = tl.load(w_tile_ptrs, mask=w_tile_mask, other=0.0)  # (BLOCK_C_OUT, BLOCK_IM2COL)

    # GEMM: (BLOCK_C_OUT, BLOCK_IM2COL) @ (BLOCK_IM2COL, BLOCK_W) -> (BLOCK_C_OUT, BLOCK_W)
    # But BLOCK_IM2COL might be > C_in*K, padded with zeros so it's fine
    conv_tile = tl.dot(w_tile, im2col_tile)  # (BLOCK_C_OUT, BLOCK_W)

    # Add bias: (BLOCK_C_OUT, 1) broadcast to (BLOCK_C_OUT, BLOCK_W)
    bias = tl.load(b_ptr + oc_offsets, mask=oc_mask, other=0.0)  # (BLOCK_C_OUT,)
    conv_tile = conv_tile + bias[:, None]

    # Softmax along C_out axis (axis=0) for each w position
    max_val = tl.max(conv_tile, axis=0)  # (BLOCK_W,)
    exp_tile = tl.exp(conv_tile - max_val[None, :])  # (BLOCK_C_OUT, BLOCK_W)
    # Zero out masked oc rows
    exp_tile = tl.where(oc_mask[:, None], exp_tile, 0.0)
    sum_exp = tl.sum(exp_tile, axis=0)  # (BLOCK_W,)
    softmax_tile = exp_tile / sum_exp[None, :]  # (BLOCK_C_OUT, BLOCK_W)

    # Store: out[b, oc, w] -> out_ptr[b * C_out * W_out + oc * W_out + w]
    out_ptrs = out_ptr + pid_b * C_out * W_out + oc_offsets[:, None] * W_out + (w_start + w_offsets[None, :])
    out_mask = oc_mask[:, None] & w_mask[None, :]
    tl.store(out_ptrs, softmax_tile, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.softmax = nn.Softmax(dim=1)
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._dilation = dilation

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self._out_channels
        K = self._kernel_size
        stride = self._stride
        padding = self._padding
        dilation = self._dilation
        effective_K = (K - 1) * dilation + 1
        W_out = (W + 2 * padding - effective_K) // stride + 1

        out = torch.empty((B, C_out, W_out), device=x.device, dtype=x.dtype)

        if stride == 1 and padding == 0 and dilation == 1:
            BLOCK_W = 32
            BLOCK_C_OUT = triton.next_power_of_2(C_out)
            BLOCK_IM2COL = triton.next_power_of_2(C_in * K)
            num_w_tiles = triton.cdiv(W_out, BLOCK_W)
            grid = (B, num_w_tiles)
            _conv1d_softmax_2d_kernel[grid](
                x, self.conv1d.weight, self.conv1d.bias, out,
                B, C_in, C_out, K, W, W_out,
                BLOCK_W=BLOCK_W,
                BLOCK_C_OUT=BLOCK_C_OUT,
                BLOCK_IM2COL=BLOCK_IM2COL,
            )
        else:
            # Fallback for general case
            conv_result = F.conv1d(x, self.conv1d.weight, self.conv1d.bias,
                                   stride=stride, padding=padding, dilation=dilation)
            # Simple softmax via torch (fallback only)
            out.copy_(F.softmax(conv_result, dim=1))

        return out
