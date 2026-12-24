import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(x_ptr, out_ptr, weight, bias, mean, var,
                         C, HW, eps, BLOCK: tl.constexpr):
    # Each program handles one (channel, hw-block).
    pid = tl.program_id(0)
    hw_blocks = tl.cdiv(HW, BLOCK)
    c = pid // hw_blocks
    hw = pid % hw_blocks
    offs = hw * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(x_ptr + c * HW + offs, mask=mask, other=0.0)
    m = tl.load(mean + c)
    v = tl.load(var + c)
    w = tl.load(weight + c)
    b = tl.load(bias + c)
    inv = tl.rsqrt(v + eps)
    y = (x - m) * inv * w + b
    tl.store(out_ptr + c * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        # Own, independent BatchNorm2d instances (fresh default running stats:
        # mean=0, var=1, weight=1, bias=0), matching a freshly-constructed
        # reference Model.
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        b1, c1, h1, w1 = x1.shape
        b2, c2, h2, w2 = x2.shape

        out1 = torch.empty((b1, c1, h1, w1), dtype=x1.dtype, device=x1.device)
        out2 = torch.empty((b2, c2, h2, w2), dtype=x2.dtype, device=x2.device)

        hw1 = h1 * w1
        hw2 = h2 * w2
        BLOCK = 1024
        hw_blocks1 = (hw1 + BLOCK - 1) // BLOCK
        hw_blocks2 = (hw2 + BLOCK - 1) // BLOCK

        _bn_normalize_kernel[(c1 * hw_blocks1,)](
            x1, out1, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            c1, hw1, self.bn1.eps, BLOCK=BLOCK,
        )
        _bn_normalize_kernel[(c2 * hw_blocks2,)](
            x2, out2, self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            c2, hw2, self.bn2.eps, BLOCK=BLOCK,
        )
        return torch.cat([out1, out2], dim=1)
