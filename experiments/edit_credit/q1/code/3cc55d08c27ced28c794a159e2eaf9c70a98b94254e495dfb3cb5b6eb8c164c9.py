import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_batchnorm_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    diag_ptr,
    C,
    N,
    HW,
    eps,
    BLOCK: tl.constexpr,
):
    # grid-strided single-pass reduction over the channel's contiguous block.
    # Canonical Ascend pattern: one contiguous range() + grid-stride loop,
    # scalar accumulator (no for-n loop, no vector accumulator).
    c = tl.program_id(0)
    base = c * (N * HW)
    total = N * HW
    num = tl.num_programs(0)
    start = tl.program_id(0)
    step = num

    offs = tl.arange(0, BLOCK)
    acc_sum = 0.0
    acc_sq = 0.0
    for s in range(start, total, step):
        x = tl.load(x_ptr + base + s + offs).to(tl.float32)
        acc_sum += tl.sum(x)
        acc_sq += tl.sum(x * x)

    mean = acc_sum / total
    var = (acc_sq - acc_sum * acc_sum / total) / (total - 1)
    inv_std = tl.rsqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    for s in range(start, total, step):
        x = tl.load(x_ptr + base + s + offs).to(tl.float32)
        y = (x - mean) * inv_std * w + b
        tl.store(out_ptr + base + s + offs, y)

    # diagnostic: reveal computed stats (does not affect returned tensor)
    tl.store(diag_ptr + c, mean)
    tl.store(diag_ptr + C + c, var)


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
        self.register_buffer('diag', torch.zeros(num_features1 + num_features2 * 2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 1024
        _bn_batchnorm_kernel[(C1,)](
            x1, out[:, :C1], self.weight1, self.bias1,
            self.diag, C1, N, HW, self.eps, BLOCK=BLOCK,
        )
        _bn_batchnorm_kernel[(C2,)](
            x2, out[:, C1:], self.weight2, self.bias2,
            self.diag, C2, N, HW, self.eps, BLOCK=BLOCK,
        )
        return out
