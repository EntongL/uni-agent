import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, num_features, seq_length, eps,
    BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    f0 = pid * BLOCK_F
    f = f0 + tl.arange(0, BLOCK_F)
    f_mask = f < num_features

    # Pass 1: compute sum and sumsq over (batch, seq) for each feature
    total = tl.zeros([BLOCK_F], dtype=tl.float32)
    total_sq = tl.zeros([BLOCK_F], dtype=tl.float32)
    for s0 in range(0, seq_length, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        s_mask = s < seq_length
        for b in range(0, batch_size):
            ptr = x_ptr + b * (num_features * seq_length) + f[:, None] * seq_length + s[None, :]
            mask = f_mask[:, None] & s_mask[None, :]
            vals = tl.load(ptr, mask=mask, other=0.0)
            total += tl.sum(vals, axis=1)
            total_sq += tl.sum(vals * vals, axis=1)

    count = batch_size * seq_length
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)

    # Load weight and bias, reshape to [BLOCK_F, 1] for broadcasting
    w = tl.load(weight_ptr + f, mask=f_mask, other=1.0)
    bias = tl.load(bias_ptr + f, mask=f_mask, other=0.0)
    w = w[:, None]
    bias = bias[:, None]
    mean = mean[:, None]
    rstd = rstd[:, None]

    # Pass 2: normalize and apply hardtanh
    for s0 in range(0, seq_length, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        s_mask = s < seq_length
        for b in range(0, batch_size):
            ptr = x_ptr + b * (num_features * seq_length) + f[:, None] * seq_length + s[None, :]
            mask = f_mask[:, None] & s_mask[None, :]
            vals = tl.load(ptr, mask=mask, other=0.0)
            normed = (vals - mean) * rstd * w + bias
            result = tl.minimum(tl.maximum(normed, -1.0), 1.0)
            tl.store(out_ptr + b * (num_features * seq_length) + f[:, None] * seq_length + s[None, :],
                     result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        batch_size, num_features, seq_length = x.shape
        out = torch.empty_like(x)
        BLOCK_F = 64
        BLOCK_S = 256
        grid = (triton.cdiv(num_features, BLOCK_F),)
        _bn_hardtanh_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, num_features, seq_length, self.eps,
            BLOCK_F=BLOCK_F, BLOCK_S=BLOCK_S,
        )
        return out
