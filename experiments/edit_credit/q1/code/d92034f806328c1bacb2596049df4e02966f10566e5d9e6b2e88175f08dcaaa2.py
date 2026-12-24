import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    N, C, W, K,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # program 0: batch, program 1: output channel
    n = tl.program_id(0)
    oc = tl.program_id(1)

    # weight shape: (out_channels, in_channels, kernel_size)
    # load weight for this output channel: (C, K)
    # x shape: (N, C, W)
    # output shape: (N, out_channels, W)  (same width, padding=1 for kernel=3)

    # We compute the conv for one (n, oc) pair across all W positions.
    # For each output position w, result = sum over c, k of x[n, c, w-1+k] * weight[oc, c, k]
    # with padding=1, so w-1+k ranges from w-1 to w+1

    # Load x for this batch: (C, W)
    # We'll process in blocks of BLOCK_W along W
    for w_start in range(0, W, BLOCK_W):
        w_offsets = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_offsets < W

        # For each k in 0..K-1, we need x[n, :, w_start-1+k + arange(BLOCK_W)]
        # Accumulate over c and k
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for c in range(0, C):
            for k in range(0, K):
                # input position: w - 1 + k (since padding=1, kernel=3)
                in_w = w_offsets - 1 + k
                in_mask = (in_w >= 0) & (in_w < W)
                x_val = tl.load(x_ptr + n * C * W + c * W + in_w, mask=in_mask, other=0.0)
                w_val = tl.load(weight_ptr + oc * C * K + c * K + k)
                acc += x_val * w_val

        # add conv bias
        cb = tl.load(conv_bias_ptr + oc)
        acc += cb

        # maximum with bias
        b_val = tl.load(bias_ptr + oc)
        result = tl.maximum(acc, b_val)

        tl.store(out_ptr + n * 16 * W + oc * W + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, x.shape[2]),
                          device=x.device, dtype=torch.float32)
        N, C, W = x.shape
        K = self.kernel_size
        grid = (N, self.out_channels)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            N, C, W, K,
            BLOCK_W=128, BLOCK_C=4,
        )
        return out
