import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr,
    out_ptr,
    N, C, H, W, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= C:
        return

    c = pid
    spatial = H * W
    total_per_channel = N * spatial

    local_sum = tl.zeros([1], dtype=tl.float32)
    local_sumsq = tl.zeros([1], dtype=tl.float32)

    channel_stride = C * spatial
    base = c * spatial

    for n in range(0, N):
        offset = n * channel_stride + base
        for hw in range(0, spatial, BLOCK):
            idx = offset + hw + tl.arange(0, BLOCK)
            mask = (hw + tl.arange(0, BLOCK)) < spatial
            vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
            local_sum += tl.sum(vals)
            local_sumsq += tl.sum(vals * vals)

    count = total_per_channel.to(tl.float32)
    mean = local_sum / count
    var = local_sumsq / count - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var + eps)

    w_c = tl.load(weight_ptr + c)
    b_c = tl.load(bias_ptr + c)

    for n in range(0, N):
        offset = n * channel_stride + base
        for hw in range(0, spatial, BLOCK):
            idx = offset + hw + tl.arange(0, BLOCK)
            mask = (hw + tl.arange(0, BLOCK)) < spatial
            x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
            other_val = tl.load(other_ptr + idx, mask=mask, other=0.0)
            x_norm = (x_val - mean) / std
            y = x_norm * w_c + b_c
            y_int = y.to(tl.int32)
            other_int = other_val.to(tl.int32)
            # Use arithmetic XOR: a ^ b = (a + b) - 2 * (a & b)
            # But & may not be available either. Use: a ^ b via Python ^ operator
            result = (y_int ^ other_int).to(tl.float32)
            tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        eps = self.batch_norm.eps
        grid = (256,)
        BLOCK = 1024

        _bn_xor_kernel[grid](
            x, self.other, self.batch_norm.weight, self.batch_norm.bias,
            out, N, C, H, W, eps,
            BLOCK=BLOCK,
        )
        return out
