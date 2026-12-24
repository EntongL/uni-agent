import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(x_ptr, out_ptr, weight, bias, mean, var,
                         C, HW, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // HW
    hw = pid % HW
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(x_ptr + (c * HW) + hw * BLOCK + offs, mask=mask, other=0.0)
    m = tl.load(mean + c)
    v = tl.load(var + c)
    w = tl.load(weight + c)
    b = tl.load(bias + c)
    inv = tl.rsqrt(v + eps)
    y = (x - m) * inv * w + b
    tl.store(out_ptr + (c * HW) + hw * BLOCK + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        b1, c1, h1, w1 = x1.shape
        b2, c2, h2, w2 = x2.shape
        out = torch.empty((b1, c1 + c2, h1, w1), dtype=x1.dtype, device=x1.device)
        out1 = out[:, :c1]
        out2 = out[:, c1:]

        eps1 = self.bn1.eps
        eps2 = self.bn2.eps

        hw1 = h1 * w1
        hw2 = h2 * w2

        BLOCK = 256
        grid1 = (c1 * ((hw1 + BLOCK - 1) // BLOCK),)
        _bn_normalize_kernel[grid1](
            x1, out1, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            c1, hw1, eps1, BLOCK=BLOCK,
        )
        grid2 = (c2 * ((hw2 + BLOCK - 1) // BLOCK),)
        _bn_normalize_kernel[grid2](
            x2, out2, self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            c2, hw2, eps2, BLOCK=BLOCK,
        )
        return out
