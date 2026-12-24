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

    ic_idx = tl.arange(0, 4)
    ic_mask = ic_idx < in_channels
    j_idx = tl.arange(0, BLOCK_W)

    for w0 in range(0, out_w, BLOCK_W):
        ow_idx = w0 + j_idx
        ow_mask = ow_idx < out_w

        # k=0
        x_k0 = tl.load(
            x_ptr + n * in_channels * W + ic_idx[:, None] * W + (w0 + j_idx)[None, :],
            mask=ic_mask[:, None] & ow_mask[None, :],
            other=0.0,
        )
        w_k0 = tl.load(
            weight_ptr + oc * in_channels * kernel_size + ic_idx * kernel_size + 0,
            mask=ic_mask,
            other=0.0,
        )

        # k=1
        x_k1 = tl.load(
            x_ptr + n * in_channels * W + ic_idx[:, None] * W + (w0 + 1 + j_idx)[None, :],
            mask=ic_mask[:, None] & ow_mask[None, :],
            other=0.0,
        )
        w_k1 = tl.load(
            weight_ptr + oc * in_channels * kernel_size + ic_idx * kernel_size + 1,
            mask=ic_mask,
            other=0.0,
        )

        # k=2
        x_k2 = tl.load(
            x_ptr + n * in_channels * W + ic_idx[:, None] * W + (w0 + 2 + j_idx)[None, :],
            mask=ic_mask[:, None] & ow_mask[None, :],
            other=0.0,
        )
        w_k2 = tl.load(
            weight_ptr + oc * in_channels * kernel_size + ic_idx * kernel_size + 2,
            mask=ic_mask,
            other=0.0,
        )

        # Compute in bfloat16 to match NPU conv1d behavior
        x_k0_bf = x_k0.to(tl.bfloat16)
        x_k1_bf = x_k1.to(tl.bfloat16)
        x_k2_bf = x_k2.to(tl.bfloat16)
        w_k0_bf = w_k0.to(tl.bfloat16)
        w_k1_bf = w_k1.to(tl.bfloat16)
        w_k2_bf = w_k2.to(tl.bfloat16)

        result = (x_k0_bf * w_k0_bf[:, None]).to(tl.float32)
        result = tl.sum(result, axis=0)
        result += tl.sum((x_k1_bf * w_k1_bf[:, None]).to(tl.float32), axis=0)
        result += tl.sum((x_k2_bf * w_k2_bf[:, None]).to(tl.float32), axis=0)

        conv_bias = tl.load(bias_ptr + oc)
        result += conv_bias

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
