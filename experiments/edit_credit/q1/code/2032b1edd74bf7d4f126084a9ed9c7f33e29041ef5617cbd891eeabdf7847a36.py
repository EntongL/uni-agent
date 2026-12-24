import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, bias_ptr, out_bias_ptr, out_ptr,
    N, W,
    in_channels, out_channels, kernel_size,
    BLOCK_W: tl.constexpr,
):
    oc = tl.program_id(0)
    n = tl.program_id(1)

    out_w = W - kernel_size + 1

    # Load full weight row for this output channel: (in_channels, kernel_size)
    # We'll load 3 separate scalars for kernel_size=3
    # weight[oc, ic, k] at flat offset: oc * in_channels * kernel_size + ic * kernel_size + k

    # For each k in kernel_size, load weight column: (in_channels,)
    # w_k[ic] = weight[oc, ic, k]

    for w0 in range(0, out_w, BLOCK_W):
        ow_idx = w0 + tl.arange(0, BLOCK_W)
        ow_mask = ow_idx < out_w

        ic_idx = tl.arange(0, 4)
        ic_mask = ic_idx < in_channels

        # Load x for all 3 k positions at once: (kernel_size, in_channels, BLOCK_W)
        # x[n, ic, w0 + k + j] for k in [0,ks), ic in [0,ic), j in [0,BW)
        # We'll do it as 3 separate loads for k=0,1,2

        # k=0
        x_k0 = tl.load(
            x_ptr + n * in_channels * W + ic_idx * W + (w0 + tl.arange(0, BLOCK_W)),
            mask=ic_mask[:, None] & ow_mask[None, :],
            other=0.0,
        )  # (4, BLOCK_W)
        w_k0 = tl.load(
            weight_ptr + oc * in_channels * kernel_size + ic_idx * kernel_size + 0,
            mask=ic_mask,
            other=0.0,
        )  # (4,)

        # k=1
        x_k1 = tl.load(
            x_ptr + n * in_channels * W + ic_idx * W + (w0 + 1 + tl.arange(0, BLOCK_W)),
            mask=ic_mask[:, None] & ow_mask[None, :],
            other=0.0,
        )  # (4, BLOCK_W)
        w_k1 = tl.load(
            weight_ptr + oc * in_channels * kernel_size + ic_idx * kernel_size + 1,
            mask=ic_mask,
            other=0.0,
        )  # (4,)

        # k=2
        x_k2 = tl.load(
            x_ptr + n * in_channels * W + ic_idx * W + (w0 + 2 + tl.arange(0, BLOCK_W)),
            mask=ic_mask[:, None] & ow_mask[None, :],
            other=0.0,
        )  # (4, BLOCK_W)
        w_k2 = tl.load(
            weight_ptr + oc * in_channels * kernel_size + ic_idx * kernel_size + 2,
            mask=ic_mask,
            other=0.0,
        )  # (4,)

        # result = sum_ic (x_k0[ic] * w_k0[ic] + x_k1[ic] * w_k1[ic] + x_k2[ic] * w_k2[ic])
        result = tl.sum(x_k0 * w_k0[:, None], axis=0) + \
                 tl.sum(x_k1 * w_k1[:, None], axis=0) + \
                 tl.sum(x_k2 * w_k2[:, None], axis=0)

        # add conv bias
        conv_bias = tl.load(bias_ptr + oc)
        result += conv_bias

        # maximum with out_bias
        out_bias_val = tl.load(out_bias_ptr + oc)
        result = tl.maximum(result, out_bias_val)

        tl.store(
            out_ptr + n * out_channels * out_w + oc * out_w + ow_idx,
            result,
            mask=ow_mask,
        )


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
        out_w = W - self.kernel_size + 1
        out = torch.empty((N, self.out_channels, out_w), device=x.device, dtype=x.dtype)

        grid = (self.out_channels, N)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            N, W,
            self.in_channels, self.out_channels, self.kernel_size,
            BLOCK_W=64,
        )
        return out
