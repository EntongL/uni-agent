import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    seq_length, eps,
    BLOCK_SEQ: tl.constexpr,
):
    # Each program handles one channel (row) of the (num_features, seq_length) tensor.
    channel = tl.program_id(0)
    row_base = x_ptr + channel * seq_length

    # Compute mean and variance over the sequence dimension.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, seq_length, BLOCK_SEQ):
        offs = start + tl.arange(0, BLOCK_SEQ)
        mask = offs < seq_length
        vals = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / seq_length
    var = total_sq / seq_length - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize and apply affine.
    for start in range(0, seq_length, BLOCK_SEQ):
        offs = start + tl.arange(0, BLOCK_SEQ)
        mask = offs < seq_length
        vals = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        w = tl.load(weight_ptr + channel).to(tl.float32)
        b = tl.load(bias_ptr + channel).to(tl.float32)
        result = norm * w + b
        tl.store(out_ptr + channel * seq_length + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_features, seq_length = x.shape
        BLOCK_SEQ = 128
        grid = (num_features,)
        _instance_norm_1d_kernel[grid](
            x, self.weight, self.bias, out,
            seq_length, self.eps,
            BLOCK_SEQ=BLOCK_SEQ,
        )
        return out
