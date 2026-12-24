import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _apply_bn_kernel(
    x_ptr, out_ptr, mean_ptr, rstd_ptr, weight_ptr, bias_ptr,
    hw, num_channels,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    n = tl.program_id(1)
    m = tl.load(mean_ptr + n)
    rstd = tl.load(rstd_ptr + n)
    w = tl.load(weight_ptr + n)
    bias = tl.load(bias_ptr + n)
    base = b * num_channels * hw + n * hw
    for start in range(0, hw, BLOCK_N):
        idx = start + tl.arange(0, BLOCK_N)
        mask = idx < hw
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - m) * rstd * w + bias
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        hw = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)

        mean1 = x1.mean(dim=(0, 2, 3))
        var1 = x1.var(dim=(0, 2, 3), unbiased=False)
        rstd1 = 1.0 / torch.sqrt(var1 + self.eps)

        mean2 = x2.mean(dim=(0, 2, 3))
        var2 = x2.var(dim=(0, 2, 3), unbiased=False)
        rstd2 = 1.0 / torch.sqrt(var2 + self.eps)

        _apply_bn_kernel[(B, C1)](
            x1, out[:, :C1], mean1, rstd1, self.weight1, self.bias1,
            hw, C1, BLOCK_N=1024,
        )
        _apply_bn_kernel[(B, C2)](
            x2, out[:, C1:], mean2, rstd2, self.weight2, self.bias2,
            hw, C2, BLOCK_N=1024,
        )
        return out
