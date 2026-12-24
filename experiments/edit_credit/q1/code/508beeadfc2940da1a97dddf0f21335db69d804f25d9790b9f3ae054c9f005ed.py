import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    HW, eps,
    BLOCK_HW: tl.constexpr,
):
    # One program per (n, c) channel. Two passes: reduce then normalize.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (n * HW + c)
    obase = out_ptr + (n * HW + c)
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)

    # Pass 1: sum and sum of squares over the channel.
    s = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    sq = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for h0 in range(0, HW, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        h_mask = h_off < HW
        x = tl.load(base + h_off, mask=h_mask, other=0.0)
        s += tl.sum(x)
        sq += tl.sum(x * x)

    mean = tl.sum(s) / HW
    var = tl.sum(sq) / HW - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Pass 2: normalize and store.
    for h0 in range(0, HW, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        h_mask = h_off < HW
        x = tl.load(base + h_off, mask=h_mask, other=0.0)
        y = (x - mean) * rstd * weight + bias
        tl.store(obase + h_off, y, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W

        out = torch.empty((B, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)

        BLOCK_HW = 256

        grid1 = (B, C1)
        _bn_train_kernel[grid1](
            x1, out, self.bn1.weight, self.bn1.bias,
            HW, self.bn1.eps,
            BLOCK_HW=BLOCK_HW,
        )

        out2 = out[:, C1:]
        grid2 = (B, C2)
        _bn_train_kernel[grid2](
            x2, out2, self.bn2.weight, self.bn2.bias,
            HW, self.bn2.eps,
            BLOCK_HW=BLOCK_HW,
        )

        return out
