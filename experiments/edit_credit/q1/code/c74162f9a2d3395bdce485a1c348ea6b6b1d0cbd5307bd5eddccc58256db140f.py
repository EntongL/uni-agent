import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_features, seq_length, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one feature (channel) row of length seq_length.
    feat = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < seq_length
    x = tl.load(x_ptr + feat * seq_length + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / seq_length
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / seq_length
    inv = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * inv
    w = tl.load(weight_ptr + feat)
    b = tl.load(bias_ptr + feat)
    y = y * w + b
    tl.store(out_ptr + feat * seq_length + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        num_features, seq_length = x.shape
        weight = self.weight.to(x.device)
        bias = self.bias.to(x.device)
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(seq_length)
        grid = (num_features,)
        _instance_norm_1d_kernel[grid](
            x, weight, bias, out,
            num_features, seq_length, self.eps,
            BLOCK=BLOCK,
        )
        return out
