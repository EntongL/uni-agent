import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gelu_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    batch_size, num_channels, height, width,
    BLOCK: tl.constexpr,
):
    # Element-wise: load x, apply batchnorm (eval mode with running stats), then GELU
    # Each program handles a tile of the output
    pid = tl.program_id(0)
    total_elements = batch_size * num_channels * height * width
    block_start = pid * BLOCK
    offs = block_start + tl.arange(0, BLOCK)
    mask = offs < total_elements

    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # Compute channel index from linear index (NCHW layout)
    # linear_idx = n * C * H * W + c * H * W + h * W + w
    hw = height * width
    c = (offs // hw) % num_channels

    w = tl.load(weight_ptr + c, mask=mask, other=1.0)
    b = tl.load(bias_ptr + c, mask=mask, other=0.0)
    rm = tl.load(running_mean_ptr + c, mask=mask, other=0.0)
    rv = tl.load(running_var_ptr + c, mask=mask, other=1.0)

    normed = (vals - rm) / tl.sqrt(rv + 1e-5) * w + b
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
        total_elements = batch_size * num_channels * height * width
        BLOCK = 1024
        grid = ((total_elements + BLOCK - 1) // BLOCK,)
        _bn_gelu_kernel[grid](
            x, out, self.weight, self.bias, self.running_mean, self.running_var,
            batch_size, num_channels, height, width,
            BLOCK=BLOCK,
        )
        return out
