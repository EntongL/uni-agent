import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, module_bias_ptr, out_ptr,
    width, out_width,
    BLOCK_W: tl.constexpr,
    BLOCK_IC: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Reference forward: y = conv(x) + module_bias, where conv is nn.Conv1d
    # (in, out, K, no padding, stride 1) which also applies its own learned
    # bias. For each output position we gather the K input taps across all
    # in_channels and reduce them with a single vectorised tl.sum so the
    # accumulation order is fixed and matches the golden as closely as fp32
    # allows.
    #   out[b, oc, o] = conv_bias[oc] + module_bias[oc]
    #                 + sum_k sum_ic x[b, ic, o+k] * W[oc, ic, k]
    b = tl.program_id(0)
    oc = tl.program_id(1)

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width
    ic_idx = tl.arange(0, BLOCK_IC)
    k_idx = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(0, BLOCK_K):
        p = o + k
        p_mask = (p >= 0) & (p < width) & o_mask
        x_vals = tl.load(
            x_ptr + b * BLOCK_IC * width + ic_idx[None, :] * width + p[:, None],
            mask=p_mask[:, None], other=0.0,
        ).to(tl.float32)
        w_vals = tl.load(
            weight_ptr + oc * BLOCK_IC * BLOCK_K + ic_idx * BLOCK_K + k
        ).to(tl.float32)
        acc += tl.sum(x_vals * w_vals[None, :], axis=1)

    cb = tl.load(conv_bias_ptr + oc).to(tl.float32)
    mb = tl.load(module_bias_ptr + oc).to(tl.float32)
    acc += cb + mb

    tl.store(
        out_ptr + b * BLOCK_IC * out_width + oc * out_width + o,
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
        conv_bias = self.conv.bias
        module_bias = self.bias
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out_width = W - K + 1

        out = torch.empty((B, C_out, out_width), device=x.device, dtype=x.dtype)

        grid = (B, C_out)
        _conv1d_bias_kernel[grid](
            x, weight, conv_bias, module_bias, out,
            W, out_width,
            BLOCK_W=256,
            BLOCK_IC=C_in,
            BLOCK_K=K,
        )
        return out
