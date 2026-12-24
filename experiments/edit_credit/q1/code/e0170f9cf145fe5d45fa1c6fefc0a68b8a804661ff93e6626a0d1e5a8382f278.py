import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    L_in, L_out,
    C_out: tl.constexpr,
    K: tl.constexpr,
):
    # one program per (batch, spatial) position
    b = tl.program_id(0)
    L0 = tl.program_id(1)
    boff = b * (C_out * L_out)  # batch offset into x and out (both [B,C_out,L] contiguous)

    c = tl.arange(0, C_out)
    k = tl.arange(0, K)

    # window input indices for this position, [K]
    in_idx = L0 + (K - 1) - k
    valid = (in_idx >= 0) & (in_idx < L_in)
    safe_in = tl.where(valid, in_idx, 0)

    # gather input taps, [K]; clamp to [0,L_in)
    xv = tl.load(x_ptr + boff + safe_in)
    xv = tl.where(valid, xv, 0.0)

    # per-tap output-channel weights, [C_out, K]; clamp to [0,C_in*L_in)
    woff = (C_out * K) * c[:, None] + in_idx[None, :]
    woff = tl.where(valid[None, :], woff, 0)
    w = tl.load(w_ptr + woff)

    # convolve + bias -> [C_out]
    acc = tl.sum(w * xv[None, :], axis=1) + tl.load(b_ptr + c)

    out_idx = boff + (C_out * L_out) * c + L0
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
            # one program per (batch, spatial) position
            _conv1d_kernel[(B, L_out)](x, self.weight, self.bias, out,
                                        L_in, L_out, C_out, K)
            return out
        return F.conv1d(x, self.weight, self.bias, self.stride, self.padding, self.dilation)
