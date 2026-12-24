import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr, out_channels, hw, N,
    BLOCK_HW: tl.constexpr,
):
    # Each program normalizes one (n, c) slice over the HW spatial dims.
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + (n * out_channels + c) * hw
    # load weight/bias
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    inv_std = 1.0 / tl.sqrt(rv + 1e-5)

    # normalize over HW
    off = tl.arange(0, BLOCK_HW)
    mask = off < hw
    x = tl.load(base + off, mask=mask, other=0.0)
    y = (x - rm) * inv_std * w + b
    out_base = out_ptr + (n * out_channels + c) * hw
    tl.store(out_base + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        b, c1, h, w = x1.shape
        c2 = x2.shape[1]
        out_channels = c1 + c2
        hw = h * w

        out = torch.empty((b, out_channels, h, w), device=x1.device, dtype=x1.dtype)

        BLOCK_HW = 128
        grid1 = (b, c1)
        _bn_normalize_kernel[grid1](
            x1, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            out, out_channels, hw, b,
            BLOCK_HW=BLOCK_HW,
        )

        grid2 = (b, c2)
        _bn_normalize_kernel[grid2](
            x2, self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            out[:, c1:], out_channels, hw, b,
            BLOCK_HW=BLOCK_HW,
        )

        return out
