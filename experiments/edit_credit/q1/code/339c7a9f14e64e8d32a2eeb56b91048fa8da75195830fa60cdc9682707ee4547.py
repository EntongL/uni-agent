import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, num_features, seq_length, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one feature
    f = tl.program_id(0)
    if f >= num_features:
        return

    # For feature f, elements are at x[b, f, s] = x_ptr + b*(F*S) + f*S + s
    # Total elements = batch_size * seq_length
    # We loop over this in 1D chunks of size BLOCK
    # The (b, s) index maps to: b = idx // S, s = idx % S
    # offset = b * (F*S) + f * S + s = (idx // S) * (F*S) + f * S + (idx % S)

    total = 0.0
    total_sq = 0.0
    total_elements = batch_size * seq_length
    for i0 in range(0, total_elements, BLOCK):
        i = i0 + tl.arange(0, BLOCK)
        mask = i < total_elements
        b = i // seq_length
        s = i % seq_length
        offset = b * (num_features * seq_length) + f * seq_length + s
        vals = tl.load(x_ptr + offset, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    count = total_elements
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)

    w = tl.load(weight_ptr + f)
    bias = tl.load(bias_ptr + f)

    for i0 in range(0, total_elements, BLOCK):
        i = i0 + tl.arange(0, BLOCK)
        mask = i < total_elements
        b = i // seq_length
        s = i % seq_length
        offset = b * (num_features * seq_length) + f * seq_length + s
        vals = tl.load(x_ptr + offset, mask=mask, other=0.0)
        normed = (vals - mean) * rstd * w + bias
        result = tl.minimum(tl.maximum(normed, -1.0), 1.0)
        tl.store(out_ptr + offset, result, mask=mask)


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
        BLOCK = 1024
        grid = (num_features,)
        _bn_hardtanh_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, num_features, seq_length, self.eps,
            BLOCK=BLOCK,
        )
        return out
