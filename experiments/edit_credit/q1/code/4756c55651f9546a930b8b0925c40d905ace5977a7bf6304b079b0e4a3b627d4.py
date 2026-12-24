import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    N, C, W, K, OW, OC,
    BLOCK_OW: tl.constexpr,
):
    n = tl.program_id(0)
    oc = tl.program_id(1)

    # Use tl.dot for the conv computation
    # im2col: (BLOCK_OW, 16) where first 9 cols are x[n, c, w+k] for c=0..2, k=0..2
    # weight_mat: (16, 16) where first col is weight[oc, c, k] for c=0..2, k=0..2, rest zeros
    # result = im2col @ weight_mat -> (BLOCK_OW, 16), take first col

    # Load weight into (16, 16) matrix, first column has the 9 weights
    w_idx = tl.arange(0, 16)
    # weight[oc, c, k] at weight_ptr + oc*C*K + c*K + k
    # For j in 0..8: c=j//3, k=j%3, weight at weight_ptr + oc*9 + j
    w_col = tl.load(weight_ptr + oc * 9 + w_idx, mask=(w_idx < 9), other=0.0)
    # Build (16, 16) matrix: first column is w_col, rest are zeros
    # weight_mat[i, j] = w_col[i] if j==0 else 0
    # We can do this by: outer product of w_col with [1,0,0,...,0]
    col_selector = tl.where(tl.arange(0, 16) == 0, 1.0, 0.0)
    weight_mat = tl.reshape(w_col, (16, 1)) * tl.reshape(col_selector, (1, 16))

    for w_start in range(0, OW, BLOCK_OW):
        w_offsets = w_start + tl.arange(0, BLOCK_OW)
        w_mask = w_offsets < OW

        # Build im2col matrix: (BLOCK_OW, 16)
        # col j (0..8): x[n, j//3, w + j%3]
        # cols 9..15: 0
        im2col = tl.zeros((BLOCK_OW, 16), dtype=tl.float32)
        for c in range(0, C):
            for k in range(0, K):
                j = c * K + k
                in_w = w_offsets + k
                x_val = tl.load(x_ptr + n * C * W + c * W + in_w, mask=w_mask, other=0.0)
                # Set column j of im2col to x_val
                # im2col[:, j] = x_val
                col_mask = tl.arange(0, 16) == j
                im2col += tl.reshape(x_val, (BLOCK_OW, 1)) * tl.reshape(
                    tl.where(col_mask, 1.0, 0.0), (1, 16)
                )

        # Compute dot product: (BLOCK_OW, 16) @ (16, 16) = (BLOCK_OW, 16)
        result_mat = tl.dot(im2col, weight_mat)
        # Take first column: (BLOCK_OW,)
        acc = tl.sum(tl.where(tl.arange(0, 16) == 0, result_mat, 0.0), axis=1)

        cb = tl.load(conv_bias_ptr + oc)
        acc += cb

        b_val = tl.load(bias_ptr + oc)
        result = tl.maximum(acc, b_val)

        tl.store(out_ptr + n * OC * OW + oc * OW + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, W = x.shape
        K = self.kernel_size
        OW = W - K + 1
        OC = self.out_channels
        out = torch.empty((N, OC, OW), device=x.device, dtype=torch.float32)
        grid = (N, OC)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            N, C, W, K, OW, OC,
            BLOCK_OW=256,
        )
        return out
