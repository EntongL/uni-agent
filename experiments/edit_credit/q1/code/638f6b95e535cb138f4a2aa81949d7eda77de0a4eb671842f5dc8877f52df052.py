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
    BLOCK_CI: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid

    offs_co = tl.arange(0, BLOCK_CO)
    offs_ci = tl.arange(0, BLOCK_CI)
    offs_cic = tl.arange(0, BLOCK_CO * BLOCK_CI)
    offs_w = tl.arange(0, BLOCK_W)

    mask_co = offs_co < C_out
    mask_ci = offs_ci < C_in
    mask_w = offs_w < W_out

    acc = tl.zeros((BLOCK_CO, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for k in range(K):
        # weight[co, ci] for this tap -> 1D (CO*CI)
        w_ptr_k = w_ptr + offs_cic * K + k
        w1d = tl.load(w_ptr_k, mask=offs_cic < (C_out * C_in), other=0.0)
        w2d = tl.reshape(w1d, (BLOCK_CO, BLOCK_CI))

        # input spatial index for this tap -> (W)
        in_pos = stride * offs_w + (k - (K - 1)) * dilation + padding
        in_mask = (in_pos >= 0) & (in_pos < W)

        # x[b, ci, in_pos] -> (CI, W)
        x_idx = b * (C_in * W) + offs_ci[:, None] * W + in_pos[None, :]
        xv = tl.load(x_ptr + x_idx, mask=mask_ci[:, None] & (mask_w[None, :] & in_mask[None, :]), other=0.0)

        # out[co, w] = sum_ci x[ci, w] * w[co, ci]
        acc += tl.sum(xv * tl.trans(w2d), axis=0)

    # conv bias [C_out]
    cbv = tl.load(cbias_ptr + offs_co, mask=mask_co, other=0.0)
    acc += cbv[:, None]

    # maximum with mbias [C_out, 1]
    mbv = tl.load(mbias_ptr + offs_co, mask=mask_co, other=0.0)
    acc = tl.maximum(acc, mbv[:, None])

    out_idx = b * (C_out * W_out) + offs_co[:, None] * W_out + offs_w[None, :]
    tl.store(out_ptr + out_idx, acc, mask=mask_co[:, None] & mask_w[None, :])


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
        BLOCK_CI = triton.next_power_of_2(C_in)
        BLOCK_W = triton.next_power_of_2(W_out)
        if BLOCK_W > 256:
            BLOCK_W = 256
        BLOCK_W = max(BLOCK_W, 1)

        grid = (B,)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            B, C_in, C_out, W, K, W_out,
            stride, padding, dilation,
            BLOCK_W=BLOCK_W, BLOCK_CO=BLOCK_CO, BLOCK_CI=BLOCK_CI,
        )
        return out
