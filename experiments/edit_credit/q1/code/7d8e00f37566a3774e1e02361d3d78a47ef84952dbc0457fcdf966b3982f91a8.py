import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_min_kernel(
    x_ptr, out_ptr,
    in_features, sequence_length, out_features,
    BLOCK_SEQ: tl.constexpr,
):
    b = tl.program_id(0)
    f = tl.program_id(1)
    base = x_ptr + (b * in_features + f) * sequence_length

    # Adaptive avg pool1d output index o maps to input range [start, end)
    # start = o * sequence_length // out_features
    # end   = (o + 1) * sequence_length // out_features
    # We compute the pooled value for each output feature, then take min over dim=2.

    # Loop over output features, accumulate min of each pooled value
    result = tl.full([1], float('inf'), dtype=tl.float32)
    for o in range(out_features):
        start = o * sequence_length // out_features
        end = (o + 1) * sequence_length // out_features
        length = end - start
        # Sum over the input range
        total = tl.zeros([BLOCK_SEQ], dtype=tl.float32)
        for s in range(0, length, BLOCK_SEQ):
            offs = s + tl.arange(0, BLOCK_SEQ)
            mask = offs < length
            vals = tl.load(base + start + offs, mask=mask, other=0.0)
            total += vals
        pooled = tl.sum(total) / length
        result = tl.minimum(result, pooled)

    tl.store(out_ptr + b * in_features + f, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        batch_size, in_features, sequence_length = x.shape
        out = torch.empty((batch_size, in_features), device=x.device, dtype=torch.float32)
        grid = (batch_size, in_features)
        _adaptive_avgpool1d_min_kernel[grid](
            x, out,
            in_features, sequence_length, self.out_features,
            BLOCK_SEQ=256,
        )
        return out
