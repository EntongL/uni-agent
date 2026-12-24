import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_prod_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    num_features, height, width,
    eps,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, channel) pair.
    b = tl.program_id(0)
    c = tl.program_id(1)

    # Load BN parameters for this channel.
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    running_mean = tl.load(running_mean_ptr + c)
    running_var = tl.load(running_var_ptr + c)

    inv_std = 1.0 / tl.sqrt(running_var + eps)
    scale = weight * inv_std

    # Base pointer for this (batch, channel) spatial slice.
    base = x_ptr + (b * num_features + c) * height * width

    # Product over all H*W elements via log-sum-exp: prod = exp(sum(log(x))).
    total = height * width
    log_sum = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for start in range(0, total, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < total
        vals = tl.load(base + offs, mask=mask, other=1.0)
        # Normalize: (x - mean) * scale + bias
        normed = (vals - running_mean) * scale + bias
        # log of normalized value; masked lanes contribute 0.
        log_sum += tl.log(tl.where(mask, normed, 1.0))

    prod = tl.exp(tl.sum(log_sum, axis=0))
    tl.store(out_ptr + b * num_features + c, prod)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.eps = 1e-5
        # Default BN params (matching nn.BatchNorm2d defaults).
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_features, height, width = x.shape
        out = torch.empty((batch_size, num_features), dtype=x.dtype, device=x.device)

        BLOCK_HW = 1024
        grid = (batch_size, num_features)
        _bn_prod_kernel[grid](
            x, self.weight, self.bias, self.running_mean, self.running_var,
            out,
            num_features, height, width,
            self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
