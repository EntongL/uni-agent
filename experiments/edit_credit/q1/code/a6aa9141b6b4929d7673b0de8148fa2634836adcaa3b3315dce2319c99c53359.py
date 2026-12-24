import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instancenorm1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr, eps, seq_length, BLOCK_SEQ: tl.constexpr):
    # Each program handles one channel (row). x is (num_features, seq_length) row-major.
    ch = tl.program_id(0)
    base = x_ptr + ch * seq_length
    # Load the full channel, compute mean and var.
    total = 0.0
    sq_total = 0.0
    for start in range(0, seq_length, BLOCK_SEQ):
        offs = start + tl.arange(0, BLOCK_SEQ)
        mask = offs < seq_length
        vals = tl.load(base + offs, mask=mask, other=0.0)
        total += tl.sum(vals)
        sq_total += tl.sum(vals * vals)
    mean = total / seq_length
    var = sq_total / seq_length - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # Normalize and store.
    for start in range(0, seq_length, BLOCK_SEQ):
        offs = start + tl.arange(0, BLOCK_SEQ)
        mask = offs < seq_length
        vals = tl.load(base + offs, mask=mask, other=0.0)
        norm = (vals - mean) * rstd
        w = tl.load(weight_ptr + ch)
        b = tl.load(bias_ptr + ch)
        result = norm * w + b
        tl.store(out_ptr + ch * seq_length + offs, result, mask=mask)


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
        seq_length = x.shape[1]
        if self.affine:
            weight = self.weight
            bias = self.bias
        else:
            weight = torch.ones(self.num_features, device=x.device)
            bias = torch.zeros(self.num_features, device=x.device)
        grid = (self.num_features,)
        _instancenorm1d_kernel[grid](
            x, weight, bias, out, self.eps, seq_length,
            BLOCK_SEQ=128,
        )
        return out
