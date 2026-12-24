import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(
    x_ptr,          # [B, C_in, W]
    w_ptr,          # [C_out, C_in, K]
    cbias_ptr,      # [C_out]
    mbias_ptr,      # [C_out, 1]
    out_ptr,        # [B, C_out, W_out]
    B, C_in, C_out, W, K, W_out,
    stride, padding, dilation,
    BLOCK_W: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid

    offs_co = tl.arange(0, BLOCK_CO)
    offs_w = tl.arange(0, BLOCK_W)

    mask_co = offs_co < C_out
    mask_w = offs_w < W_out
    mask_out = mask_co[:, None] & mask_w[None, :]

    # DIAGNOSTIC: same fp32 accumulation as the previous candidate, but store
    # (100*ci + k) of the *last* executed term instead of the value, to reveal
    # which (ci,k) term each output actually receives.  This is instrumentation
    # only; the accumulation path is unchanged from the fp32 attempt.
    acc = tl.zeros((BLOCK_CO, BLOCK_W), dtype=tl.float32)
    tag = tl.zeros((BLOCK_CO, BLOCK_W), dtype=tl.float32)

    for ci in range(C_in):
        for k in range(K):
            wv = tl.load(w_ptr + (offs_co * C_in + ci) * K + k, mask=mask_co, other=0.0)
            in_pos = stride * offs_w + k * dilation - padding
            in_mask = (in_pos >= 0) & (in_pos < W)
            x_idx = b * (C_in * W) + ci * W + in_pos
            xv = tl.load(x_ptr + x_idx, mask=mask_w & in_mask, other=0.0)
            acc = acc + (xv[None, :] * wv[:, None])
            tag = (100.0 * ci + k)

    cbv = tl.load(cbias_ptr + offs_co)  # [C_out]
    acc = acc + cbv[:, None]
    mbv = tl.load(mbias_ptr + offs_co)  # [C_out]
    acc = tl.maximum(acc, mbv[:, None])

    out_idx = b * (C_out * W_out) + offs_co[:, None] * W_out + offs_w[None, :]
    tl.store(out_ptr + out_idx, tag, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        W_out = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_CO = triton.next_power_of_2(C_out)
        BLOCK_W = triton.next_power_of_2(W_out)
        if BLOCK_W > 256:
            BLOCK_W = 256
        BLOCK_W = max(BLOCK_W, 1)

        grid = (B,)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            B, C_in, C_out, W, K, W_out,
            stride, padding, dilation,
            BLOCK_W=BLOCK_W, BLOCK_CO=BLOCK_CO,
        )
        return out
