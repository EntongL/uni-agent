import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    N, C, W, K, OW, OC,
    BLOCK_W: tl.constexpr,
):
    # program 0: batch, program 1: output channel
    n = tl.program_id(0)
    oc = tl.program_id(1)

    # Conv1d with padding=0, stride=1, dilation=1
    # out[w] = sum_c sum_k x[n, c, w+k] * weight[oc, c, k] + conv_bias[oc]
    # output width OW = W - K + 1
    # Then: result = maximum(out, bias[oc])

    for w_start in range(0, OW, BLOCK_W):
        w_offsets = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_offsets < OW

        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for c in range(0, C):
            for k in range(0, K):
                in_w = w_offsets + k
                in_mask = (in_w >= 0) & (in_w < W)
                x_val = tl.load(x_ptr + n * C * W + c * W + in_w, mask=in_mask, other=0.0)
                w_val = tl.load(weight_ptr + oc * C * K + c * K + k)
                acc += x_val * w_val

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
            BLOCK_W=128,
        )
        return out
