import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    # Fused BatchNorm2d (train mode) + bitwise_xor
    # Grid: C programs, each handles one channel entirely
    # Uses float64 accumulation for numerical stability
    c = tl.program_id(0)

    # Phase 1: compute mean using float64 accumulation
    _sum = tl.zeros([1], dtype=tl.float64)
    for n in range(0, N):
        base_idx = (n * C + c) * HW
        for h_base in range(0, HW, BLOCK):
            h_offs = h_base + tl.arange(0, BLOCK)
            mask = h_offs < HW
            vals = tl.load(x_ptr + base_idx + h_offs, mask=mask, other=0.0)
            _sum += tl.sum(vals.to(tl.float64))
    count = tl.cast(N * HW, tl.float64)
    mean_f64 = _sum / count
    mean = mean_f64.to(tl.float32)

    # Phase 2: compute variance using two-pass with float64
    _var_sum = tl.zeros([1], dtype=tl.float64)
    for n in range(0, N):
        base_idx = (n * C + c) * HW
        for h_base in range(0, HW, BLOCK):
            h_offs = h_base + tl.arange(0, BLOCK)
            mask = h_offs < HW
            vals = tl.load(x_ptr + base_idx + h_offs, mask=mask, other=0.0)
            diff = vals.to(tl.float64) - mean_f64
            _var_sum += tl.sum(diff * diff)
    var = (_var_sum / count).to(tl.float32)

    # Load weight and bias for this channel
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    # Phase 3: apply batchnorm and xor, write to out_ptr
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
            x, self.other,
            self.batch_norm.weight, self.batch_norm.bias,
            out,
            N, C, HW, eps,
            BLOCK=1024,
            num_warps=4,
        )
        return out
