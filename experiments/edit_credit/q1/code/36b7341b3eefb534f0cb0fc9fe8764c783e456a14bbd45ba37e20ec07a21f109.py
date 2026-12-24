import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                            B, C, H, W,
                            BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    # nn.PReLU: keep positive values, scale negatives by the learned weight.
    w = tl.load(weight_ptr)
    b = tl.load(bias_ptr + pid_c)

    x_base = x_ptr + pid_b * (C * H * W) + pid_c * (H * W)
    o_base = out_ptr + pid_b * (C * H * W) + pid_c * (H * W)

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    x = tl.load(x_base + offs_h[:, None] * W + offs_w[None, :], mask=mask, other=0.0)

    # Standard PReLU: where(x > 0, x, x * w).  (tl.maximum(x, 0) * w is
    # LeakyReLU and is wrong: it scales the positive side and keeps the
    # negative side unchanged.)
    x = tl.where(x > 0.0, x, x * w)

    # Keep the lower triangle (diagonal included); zero the rest.  This
    # matches this backend's torch.tril.  The full tile is then written so the
    # +bias add never leaks into masked-out elements.
    keep = offs_h[:, None] >= offs_w[None, :]
    x = tl.where(keep, x, 0.0)
    x = x + b

    tl.store(o_base + offs_h[:, None] * W + offs_w[None, :], x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        w = self.prelu.weight.reshape(-1)[0:1]
        grid = (B, C)
        _prelu_tril_bias_kernel[grid](x, out, w, self.bias, B, C, H, W,
                                      BLOCK_H=32, BLOCK_W=32)
        return out
