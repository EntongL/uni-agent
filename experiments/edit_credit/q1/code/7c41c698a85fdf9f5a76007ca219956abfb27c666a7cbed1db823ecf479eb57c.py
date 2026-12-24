import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_gemm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size, out_width,
    BLOCK_W: tl.constexpr,
):
    # out[b, oc, o] = sum_{k} sum_{ic} x[b, ic, o+k] * W[oc, ic, k] + bias[oc]
    # Full im2col-GEMM form of nn.Conv1d(in, out, K) (no padding, stride 1)
    # followed by the (out_channels, 1) module bias.
    b = tl.program_id(0)
    oc = tl.program_id(1)

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(kernel_size):
        p = o + k
        p_mask = (p >= 0) & (p < width) & o_mask
        for ic in range(in_channels):
            x_vals = tl.load(
                x_ptr + b * in_channels * width + ic * width + p,
                mask=p_mask, other=0.0,
            ).to(tl.float32)
            w_val = tl.load(
                weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k
            )
            acc += x_vals * w_val

    b_val = tl.load(bias_ptr + oc).to(tl.float32)
    acc += b_val

    tl.store(
        out_ptr + b * out_channels * out_width + oc * out_width + o,
        acc.to(out_ptr.dtype.element_ty),
        mask=o_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.l1_loss = nn.L1Loss()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight
        bias = self.bias
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out_width = W - K + 1

        out = torch.empty((B, C_out, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 256
        grid = (B, C_out)
        _conv1d_gemm_kernel[grid](
            x, weight, bias, out,
            C_in, C_out, W, K, out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
