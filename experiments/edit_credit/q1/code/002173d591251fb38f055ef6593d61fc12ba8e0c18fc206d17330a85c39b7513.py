import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C_in, C_out, K,
    L_in, L_out,
    BL,
):
    pid = tl.program_id(0)
    L0 = pid * BL
    l = L0 + tl.arange(0, BL)

    # valid receptive field: L_in = L_out + K - 1  (stride 1, pad 0, dil 1)
    i = l + (K - 1)
    k = tl.arange(0, K)
    in_idx = i[:, None] - k[None, :]
    valid = (in_idx >= 0) & (in_idx < L_in)
    in_idx = tl.where(valid, in_idx, 0)

    # [C_in, K] window weights, w[o, i, k] at offset o*C_in*K + i*K + k
    woff = (C_in * K) * tl.arange(0, C_out)[:, None] + i[None, :]
    w = tl.load(w_ptr + woff, mask=valid[None, :], other=0.0)
    xv = tl.load(x_ptr + in_idx, mask=valid, other=0.0)

    acc = tl.sum(w * xv[None, :, :], axis=1)
    acc += tl.load(b_ptr + tl.arange(0, C_out))[:, None]

    out_idx = (C_out * L_out) * tl.arange(0, C_out)[:, None] + l[None, :]
    tl.store(out_ptr + out_idx, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

        fan_out = in_channels * kernel_size
        std = 1.0 / math.sqrt(fan_out)
        b = math.sqrt(3) * std
        self.weight = nn.Parameter(torch.empty((out_channels, in_channels, kernel_size)).uniform_(-b, b))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels).uniform_(-std, std))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (self.in_channels == 1 and self.stride == 1 and self.padding == 0
                and self.dilation == 1 and x.is_contiguous()):
            B, C_in, L_in = x.shape
            C_out, K = self.out_channels, self.kernel_size
            L_out = L_in - K + 1
            out = torch.empty((B, C_out, L_out), dtype=x.dtype, device=x.device)
            BL = 32
            grid = (triton.cdiv(L_out, BL),)
            _conv1d_kernel[grid](x, self.weight, self.bias, out,
                                 C_in, C_out, K, L_in, L_out, BL)
            return out
        return F.conv1d(x, self.weight, self.bias, self.stride, self.padding, self.dilation)
