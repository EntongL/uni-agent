import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instancenorm1d_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    num_features, seq_length, eps,
    BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr,
):
    # Each program handles one row (one channel)
    pid = tl.program_id(0)
    if pid >= num_features:
        return
    # Load the row: x[pid, :]
    cols = tl.arange(0, BLOCK_L)
    col_mask = cols < seq_length
    row = tl.load(x_ptr + pid * seq_length + cols, mask=col_mask, other=0.0)

    # Compute mean and variance across the sequence dimension
    mean = tl.sum(row) / seq_length
    centered = row - mean
    var = tl.sum(centered * centered) / seq_length

    # Normalize
    norm = centered / tl.sqrt(var + eps)

    # Load weight and bias for this channel
    w = tl.load(weight_ptr + pid)
    b = tl.load(bias_ptr + pid)

    # Apply affine transform
    result = norm * w + b

    # Store
    tl.store(out_ptr + pid * seq_length + cols, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.instance_norm = nn.InstanceNorm1d(num_features, eps=eps, momentum=momentum, affine=affine)

    def forward(self, x):
        out = torch.empty_like(x)
        num_features = x.shape[0]
        seq_length = x.shape[1]
        BLOCK_L = triton.next_power_of_2(seq_length)
        grid = (num_features,)
        _instancenorm1d_kernel[grid](
            x, out,
            self.instance_norm.weight, self.instance_norm.bias,
            num_features, seq_length, self.instance_norm.eps,
            BLOCK_C=BLOCK_L, BLOCK_L=BLOCK_L,
        )
        return out
