import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    num_channels, height_width, eps,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.num_programs(0)
    hw = height_width
    for base in range(0, num_channels, n):
        c = base + pid
        if c < num_channels:
            # load whole channel: hw elements
            acc_sum = tl.zeros((BLOCK_HW,), dtype=tl.float32)
            acc_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
            for off in tl.range(0, hw, BLOCK_HW):
                idx = off + tl.arange(0, BLOCK_HW)
                mask = idx < hw
                v = tl.load(x_ptr + c * hw + idx, mask=mask, other=0.0).to(tl.float32)
                acc_sum += v
                acc_sq += v * v
            total = tl.sum(acc_sum)
            total_sq = tl.sum(acc_sq)
            mean = total / hw
            var = total_sq / hw - mean * mean
            rstd = tl.math.rsqrt(var + eps)
            w = tl.load(weight_ptr + c).to(tl.float32)
            b = tl.load(bias_ptr + c).to(tl.float32)
            for off in tl.range(0, hw, BLOCK_HW):
                idx = off + tl.arange(0, BLOCK_HW)
                mask = idx < hw
                v = tl.load(x_ptr + c * hw + idx, mask=mask, other=0.0).to(tl.float32)
                y = (v - mean) * rstd * w + b
                tl.store(out_ptr + c * hw + idx, y, mask=mask)


def _apply_bn(x, weight, bias, eps, out):
    b, c, h, w = x.shape
    hw = h * w
    BLOCK_HW = 1024
    grid = (min(c, 256),)
    _batchnorm_kernel[grid](
        x, out, weight, bias,
        c, hw, eps,
        BLOCK_HW=BLOCK_HW,
        num_warps=4,
    )


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.weight1 = torch.ones(num_features1)
        self.bias1 = torch.zeros(num_features1)
        self.weight2 = torch.ones(num_features2)
        self.bias2 = torch.zeros(num_features2)
        self.eps = 1e-5

    def forward(self, x1, x2):
        b, c1, h, w = x1.shape
        c2 = x2.shape[1]
        out = torch.empty((b, c1 + c2, h, w), dtype=x1.dtype, device=x1.device)
        w1 = self.weight1.to(device=x1.device)
        b1 = self.bias1.to(device=x1.device)
        w2 = self.weight2.to(device=x1.device)
        b2 = self.bias2.to(device=x1.device)
        out1 = out[:, :c1]
        out2 = out[:, c1:]
        _apply_bn(x1, w1, b1, self.eps, out1)
        _apply_bn(x2, w2, b2, self.eps, out2)
        return out
