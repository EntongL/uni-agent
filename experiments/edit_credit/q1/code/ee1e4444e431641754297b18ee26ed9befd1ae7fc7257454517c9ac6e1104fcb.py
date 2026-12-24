import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_fused_kernel(
    x_ptr, other_ptr, out_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    # Fused BatchNorm2d (train mode) + bitwise_xor kernel
    # Single kernel: first compute stats, then apply
    # Grid: C programs, each handles one channel
    c = tl.program_id(0)

    # Phase 1: compute mean and var for this channel
    _sum = 0.0
    _sum_sq = 0.0
    for n in range(0, N):
        base_idx = (n * C + c) * HW
        for h_base in range(0, HW, BLOCK):
            h_offs = h_base + tl.arange(0, BLOCK)
            mask = h_offs < HW
            vals = tl.load(x_ptr + base_idx + h_offs, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sum_sq += tl.sum(vals * vals)
    count = tl.cast(N * HW, tl.float32)
    mean = _sum / count
    var = _sum_sq / count - mean * mean

    # Phase 2: apply batchnorm and xor
    w = tl.load(x_ptr + c * 0)  # dummy to avoid unused warning - actually we need weight/bias
    # We need weight and bias - let's pass them as pointers
    # Actually let me restructure to pass weight/bias pointers


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr, out_ptr, weight_ptr, bias_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    # Fused BatchNorm2d (train mode) + bitwise_xor
    # Grid: C programs, each handles one channel entirely
    c = tl.program_id(0)

    # Phase 1: compute mean and var for this channel over N*HW elements
    _sum = 0.0
    _sum_sq = 0.0
    for n in range(0, N):
        base_idx = (n * C + c) * HW
        for h_base in range(0, HW, BLOCK):
            h_offs = h_base + tl.arange(0, BLOCK)
            mask = h_offs < HW
            vals = tl.load(x_ptr + base_idx + h_offs, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sum_sq += tl.sum(vals * vals)
    count = tl.cast(N * HW, tl.float32)
    mean = _sum / count
    var = _sum_sq / count - mean * mean

    # Load weight and bias for this channel
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    # Phase 2: apply batchnorm and xor, write output
    for n in range(0, N):
        base_idx = (n * C + c) * HW
        for h_base in range(0, HW, BLOCK):
            h_offs = h_base + tl.arange(0, BLOCK)
            mask = h_offs < HW
            x = tl.load(x_ptr + base_idx + h_offs, mask=mask, other=0.0)
            normed = (x - mean) / tl.sqrt(var + eps) * w + b
            other_val = tl.load(other_ptr + base_idx + h_offs, mask=mask, other=0)
            result = ((normed.to(tl.int32) ^ other_val.to(tl.int32))).to(tl.float32)
            tl.store(out_ptr + base_idx + h_offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps
        out = torch.empty_like(x)

        _bn2d_xor_kernel[(C,)](
            x, self.other, out,
            self.batch_norm.weight, self.batch_norm.bias,
            N, C, HW, eps,
            BLOCK=1024,
            num_warps=4,
        )
        return out
