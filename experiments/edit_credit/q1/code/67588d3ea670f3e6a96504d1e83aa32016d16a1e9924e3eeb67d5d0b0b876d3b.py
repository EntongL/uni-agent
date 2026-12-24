import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gelu_kernel(
    x_ptr, out_ptr, mean_ptr, inv_std_ptr, weight_ptr, bias_ptr,
    batch_size, num_channels, height, width,
    BLOCK: tl.constexpr,
):
    # Element-wise: load x, apply batchnorm using precomputed stats, then GELU
    pid = tl.program_id(0)
    total_elements = batch_size * num_channels * height * width
    block_start = pid * BLOCK
    offs = block_start + tl.arange(0, BLOCK)
    mask = offs < total_elements

    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # Compute channel index from linear index (NCHW layout)
    hw = height * width
    c = (offs // hw) % num_channels

    mean = tl.load(mean_ptr + c, mask=mask, other=0.0)
    inv_std = tl.load(inv_std_ptr + c, mask=mask, other=1.0)
    w = tl.load(weight_ptr + c, mask=mask, other=1.0)
    b = tl.load(bias_ptr + c, mask=mask, other=0.0)

    normed = (vals - mean) * inv_std * w + b
    # GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * normed * (1.0 + tl.math.erf(normed * 0.7071067811865476))
    tl.store(out_ptr + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]

        # Compute batch statistics the same way PyTorch does in training mode
        # Reshape to (C, N*H*W) for per-channel stats
        x_reshaped = x.permute(1, 0, 2, 3).reshape(num_channels, -1)
        mean = x_reshaped.mean(dim=1)
        var = x_reshaped.var(dim=1, unbiased=False)
        inv_std = torch.rsqrt(var + 1e-5)

        total_elements = batch_size * num_channels * height * width
        BLOCK = 1024
        grid = ((total_elements + BLOCK - 1) // BLOCK,)
        _bn_gelu_kernel[grid](
            x, out, mean, inv_std, self.weight, self.bias,
            batch_size, num_channels, height, width,
            BLOCK=BLOCK,
        )
        return out
