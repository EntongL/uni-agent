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
    stride, padding, dilation, groups,
    BLOCK_W: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_b = tl.arange(0, 1)[:, None, None]
    offs_co = tl.arange(0, BLOCK_CO)[None, :, None]
    offs_w = tl.arange(0, BLOCK_W)[None, None, :]

    mask_co = offs_co < C_out
    mask_w = offs_w < W_out
    mask = mask_co & mask_w

    acc = tl.zeros((1, BLOCK_CO, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for k in range(K):
        # input spatial index for this tap
        in_pos = stride * offs_w + (k - (K - 1)) * dilation + padding
        in_mask = (in_pos >= 0) & (in_pos < W)
        offs_ci = tl.arange(0, BLOCK_CI)[None, None, :]
        ci_mask = offs_ci < C_in
        # weight[co, ci, k]
        w_ptr_k = w_ptr + (offs_co * C_in + offs_ci) * K + k
        wv = tl.load(w_ptr_k, mask=mask_co & ci_mask, other=0.0)
        # x[b, ci, in_pos]
        x_idx = offs_b * (C_in * W) + offs_ci * W + in_pos
        xv = tl.load(x_ptr + x_idx, mask=mask_w & in_mask & ci_mask, other=0.0)
        acc += xv * wv

    # conv bias [C_out]
    cbv = tl.load(cbias_ptr + offs_co, mask=mask_co, other=0.0)
    acc += cbv

    # maximum with mbias [C_out, 1]
    mbv = tl.load(mbias_ptr + offs_co, mask=mask_co, other=0.0)
    acc = tl.maximum(acc, mbv)

    out_ptr_idx = offs_b * (C_out * W_out) + offs_co * W_out + offs_w
    tl.store(out_ptr + out_ptr_idx, acc, mask=mask)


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
        groups = self.conv.groups
        W_out = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_CO = triton.next_power_of_2(C_out)
        BLOCK_CI = triton.next_power_of_2(C_in)
        BLOCK_W = triton.next_power_of_2(W_out)
        if BLOCK_W > 256:
            BLOCK_W = 256
        BLOCK_W = max(BLOCK_W, 1)

        grid = (B,)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            B, C_in, C_out, W, K, W_out,
            stride, padding, dilation, groups,
            BLOCK_W=BLOCK_W, BLOCK_CO=BLOCK_CO, BLOCK_CI=BLOCK_CI,
        )
        return out
