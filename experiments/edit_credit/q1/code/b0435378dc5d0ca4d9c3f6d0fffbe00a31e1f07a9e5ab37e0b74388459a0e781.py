import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softplus_conv1d_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, out_bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size, batch_size,
    block_w: tl.constexpr
):
    pid = tl.program_id(0)
    b = pid // out_channels
    oc = pid % out_channels

    out_width = width - kernel_size + 1
    w_offs = tl.arange(0, block_w)
    w_mask = w_offs < out_width

    # K dimension: in_channels * kernel_size = 9, pad to 16
    K: tl.constexpr = 16

    # Build im2col matrix: (K, block_w)
    # im2col[ic * kernel_size + k, w] = softplus(x[b, ic, w + k])
    im2col = tl.zeros((K, block_w), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            x_raw = tl.load(x_ptr + b * in_channels * width + ic * width + w_offs + k, mask=w_mask, other=0.0)
            x_sp = tl.log(1.0 + tl.exp(x_raw))
            im2col = tl.where((tl.arange(0, K) == ic * kernel_size + k)[:, None], x_sp[None, :], im2col)

    # Build weight row: (K,) -> expand to (1, K) for dot
    # weight[oc, ic, k] is at weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k
    w_vec = tl.zeros((K,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
            w_vec = tl.where(tl.arange(0, K) == ic * kernel_size + k, w_val, w_vec)

    # Use tl.dot: (16, 16) @ (16, block_w) -> (16, block_w)
    # We need M >= 16, so pad to 16x16
    # A = (16, 16): row 0 is w_vec, rest are 0
    # B = (16, block_w): im2col
    # But tl.dot requires both args to be 2D with dims >= 16
    # Let's make A be (16, 16) where only row 0 has w_vec
    # Actually, tl.dot(A, B) where A is (M, K) and B is (K, N)
    # We want result[0, :] = w_vec @ im2col
    # So A should be (16, 16) with A[0, :] = w_vec, A[1:, :] = 0
    # B should be (16, block_w) = im2col

    # Create A as (16, 16): only first row is w_vec
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    A = tl.where(rows[:, None] == 0, w_vec[None, :], tl.zeros((16, 16), dtype=tl.float32))

    # B is im2col: (16, block_w)
    B = im2col

    # C = A @ B: (16, block_w)
    C = tl.dot(A, B)

    # Result is C[0, :]
    result = C[0, :]

    cbias = tl.load(conv_bias_ptr + oc)
    result += cbias

    obias = tl.load(out_bias_ptr + oc)
    result += obias

    tl.store(out_ptr + b * out_channels * out_width + oc * out_width + w_offs, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        kernel_size = self.conv1d.kernel_size[0]
        out_width = width - kernel_size + 1

        out = torch.empty(batch_size, self.conv1d.out_channels, out_width, device=x.device, dtype=x.dtype)
        block_w = 256
        grid = (batch_size * self.conv1d.out_channels,)
        _fused_softplus_conv1d_bias_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            in_channels, self.conv1d.out_channels, width, kernel_size, batch_size,
            block_w=block_w,
        )

        return out
