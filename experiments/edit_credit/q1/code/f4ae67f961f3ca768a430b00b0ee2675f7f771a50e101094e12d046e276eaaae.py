import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_features, seq_length, eps,
    BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    f0 = pid * BLOCK_F
    f = f0 + tl.arange(0, BLOCK_F)
    f_mask = f < num_features

    # x layout: [batch, num_features, seq_length]; batch dim is outer
    # Compute mean/var over batch and seq for each feature.
    # Total elements per feature = batch * seq_length
    # We loop over the flattened (batch*seq) axis.
    total = tl.cdiv(seq_length, BLOCK_S)
    # batch is implicit: we treat the input as [batch, F, S]
    # Sum over all batch and seq for each feature.
    # We'll loop over seq in blocks and accumulate; batch handled by outer stride.
    # Actually x is 3D [B, F, S]. For a given feature f, elements are at
    # x[b, f, s] for b in [0,B), s in [0,S).
    # We flatten b*s into one axis of length B*S.
    # But we don't know B here directly; pass it.
    # Instead, compute via two passes over the data.

    # Pass 1: compute sum and sumsq
    # We need batch size. Encode it: total_elements = B * S
    # Let's just loop over the full flattened axis for this feature.
    # x_ptr + b * (F*S) + f * S + s
    # For fixed f, stride over (b, s): element index = b*(F*S) + f*S + s
    # We can loop s in blocks of BLOCK_S, and for each s-block sum over all b.
    # But B is not passed. Let's pass B.

    # Recompute: we'll pass batch as an argument via num_features trick.
    # Actually simpler: pass batch_size.
    # Let me restructure - pass batch_size.


@triton.jit
def _bn_hardtanh_kernel_v2(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, num_features, seq_length, eps,
    BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    f0 = pid * BLOCK_F
    f = f0 + tl.arange(0, BLOCK_F)
    f_mask = f < num_features

    # Pass 1: compute sum and sumsq over (batch, seq) for each feature
    total = 0.0
    total_sq = 0.0
    for s0 in range(0, seq_length, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        s_mask = s < seq_length
        # x[b, f, s] -> offset = b * (F*S) + f * S + s
        # Sum over all b: for each (f, s), sum x[b, f, s] over b
        # We loop over batch in the inner dimension
        for b in range(0, batch_size):
            ptr = x_ptr + b * (num_features * seq_length) + f[:, None] * seq_length + s[None, :]
            mask = f_mask[:, None] & s_mask[None, :]
            vals = tl.load(ptr, mask=mask, other=0.0)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)

    count = batch_size * seq_length
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)

    # Pass 2: normalize and apply hardtanh
    for s0 in range(0, seq_length, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        s_mask = s < seq_length
        for b in range(0, batch_size):
            ptr = x_ptr + b * (num_features * seq_length) + f[:, None] * seq_length + s[None, :]
            mask = f_mask[:, None] & s_mask[None, :]
            vals = tl.load(ptr, mask=mask, other=0.0)
            w = tl.load(weight_ptr + f, mask=f_mask, other=1.0)
            bias = tl.load(bias_ptr + f, mask=f_mask, other=0.0)
            normed = (vals - mean) * rstd * w + bias
            result = tl.minimum(tl.maximum(normed, -1.0), 1.0)
            tl.store(ptr, result, mask=mask)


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
        _bn_hardtanh_kernel_v2[grid](
            x, self.weight, self.bias, out,
            batch_size, num_features, seq_length, self.eps,
            BLOCK_F=BLOCK_F, BLOCK_S=BLOCK_S,
        )
        return out
