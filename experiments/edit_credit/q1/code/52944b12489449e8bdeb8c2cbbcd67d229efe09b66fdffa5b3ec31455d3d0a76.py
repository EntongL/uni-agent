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
    # Each program handles one feature (channel).
    feat = tl.program_id(0)
    x_base = x_ptr + feat * seq_length
    w_base = weight_ptr + feat
    b_base = bias_ptr + feat
    out_base = out_ptr + feat * seq_length

    # Load the whole sequence for this feature in tiles, accumulate stats.
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, seq_length, BLOCK_SEQ):
        offs = start + tl.arange(0, BLOCK_SEQ)
        mask = offs < seq_length
        vals = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / seq_length
    var = total_sq / seq_length - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize and write out.
    for start in range(0, seq_length, BLOCK_SEQ):
        offs = start + tl.arange(0, BLOCK_SEQ)
        mask = offs < seq_length
        vals = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        w = tl.load(w_base).to(tl.float32)
        b = tl.load(b_base).to(tl.float32)
        result = norm * w + b
        tl.store(out_base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_features, seq_length = x.shape
        BLOCK_SEQ = 128
        grid = (num_features,)
        if self.affine:
            weight = self.weight
            bias = self.bias
        else:
            weight = torch.ones(num_features, device=x.device)
            bias = torch.zeros(num_features, device=x.device)
        _instance_norm_1d_kernel[grid](
            x, weight, bias, out,
            seq_length, self.eps,
            BLOCK_SEQ=BLOCK_SEQ,
        )
        return out
