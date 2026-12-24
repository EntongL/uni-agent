import torch
import triton
import triton.language as tl


@triton.jit
def _instancenorm1d_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    seq_length, eps, num_channels, affine,
    BLOCK_SEQ: tl.constexpr,
):
    channel = tl.program_id(0)
    # Load the entire channel
    seq_offsets = tl.arange(0, BLOCK_SEQ)
    mask = seq_offsets < seq_length
    x = tl.load(x_ptr + channel * seq_length + seq_offsets, mask=mask, other=0.0)
    # Compute mean and variance
    mean = tl.sum(x) / seq_length
    diff = x - mean
    var = tl.sum(diff * diff) / seq_length
    std = tl.sqrt(var + eps)
    # Normalize
    y = diff / std
    if affine:
        w = tl.load(weight_ptr + channel)
        b = tl.load(bias_ptr + channel)
        y = y * w + b
    tl.store(out_ptr + channel * seq_length + seq_offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.num_features = num_features
        if affine:
            self.weight = torch.ones(num_features)
            self.bias = torch.zeros(num_features)
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        out = torch.empty_like(x)
        seq_length = x.shape[1]
        num_channels = x.shape[0]
        # Choose BLOCK_SEQ as next power of 2 >= seq_length
        BLOCK_SEQ = max(16, triton.next_power_of_2(seq_length))
        grid = (num_channels,)
        affine_flag = 1 if self.affine else 0
        weight_ptr = self.weight if self.affine else x
        bias_ptr = self.bias if self.affine else x
        _instancenorm1d_kernel[grid](
            x, out, weight_ptr, bias_ptr,
            seq_length, self.eps, num_channels, affine_flag,
            BLOCK_SEQ=BLOCK_SEQ,
        )
        return out
